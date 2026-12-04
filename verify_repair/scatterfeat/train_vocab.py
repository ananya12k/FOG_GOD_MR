#!/usr/bin/env python3
"""Train a DBoW3 vocabulary (same structure as Rover's: k=10, L=6, binary 256-bit, TF-IDF, L1)
on ScatterPoint descriptors from the clear SubT-MRS TRAINING sequences only.

Binarisation mirrors Rover (KeyFrame::binarize_descriptors): bit = descriptor element > 0.
Clustering mirrors DBoW3's hierarchical k-majority (k-means++ seeding, Hamming distance,
per-bit majority centres). Output is DBoW3 YAML (.yml.gz) loadable by Rover-SLAM.
"""
import argparse
import gzip
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch

from model import ScatterPoint

ONNX = "/scratch/hanvitha/SLAM_Benchmark/Rover-SLAM/onnxmodel/superpoint.onnx"
ROOT = Path("/scratch/hanvitha/SLAM_Benchmark/scatterfeat")
POP = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1).astype(np.int32)


def ham(a, b):  # a: (n,32) packed, b: (m,32) packed -> (n,m)
    return POP[np.bitwise_xor(a[:, None, :], b[None, :, :])].sum(-1)


def kmajority(X, k, iters=10, rng=None):
    n = len(X)
    if n <= k:
        return [np.array([i]) for i in range(n)], X.copy()
    c = [X[rng.integers(n)]]                                  # k-means++ seeding
    d = ham(X, np.stack(c))[:, 0].astype(np.float64)
    for _ in range(1, k):
        p = d ** 2
        p = p / p.sum() if p.sum() > 0 else np.full(n, 1.0 / n)
        c.append(X[rng.choice(n, p=p)])
        d = np.minimum(d, ham(X, c[-1][None])[:, 0])
    C = np.stack(c)
    bits = np.unpackbits(X, axis=1)
    assign = None
    for _ in range(iters):
        a = ham(X, C).argmin(1)
        if assign is not None and (a == assign).all():
            break
        assign = a
        for j in range(k):
            m = assign == j
            if m.any():
                C[j] = np.packbits((bits[m].mean(0) >= 0.5).astype(np.uint8))
    groups = [np.where(assign == j)[0] for j in range(k)]
    keep = [j for j in range(k) if len(groups[j])]
    return [groups[j] for j in keep], C[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="ScatterPoint run dir, or 'superpoint' for the original SuperPoint (control)")
    ap.add_argument("--frames", type=int, default=3000)
    ap.add_argument("--kp", type=int, default=300)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    random.seed(0)
    if a.run == "superpoint":
        net = ScatterPoint(ONNX, use_stem=False, use_film=False, use_rel=False).cuda().eval()
    else:
        args = json.loads((ROOT / "runs" / a.run / "args.json").read_text())
        net = ScatterPoint(ONNX, use_stem=not args["no_stem"], use_film=not args["no_film"], use_rel=not args["no_rel"],
                           use_sin=args.get("sin", False)).cuda().eval()
        net.load_state_dict(torch.load(ROOT / "runs" / a.run / "last.pt"))
    files = sorted(p for p in (ROOT / "data/train_pool").glob("*.png") if not p.stem.endswith("_d"))
    files = random.sample(files, min(a.frames, len(files)))
    per_img = []
    for f in files:
        g = cv2.imread(str(f), 0)
        g = cv2.resize(g, (480, int(round(480 * g.shape[0] / g.shape[1]))), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(g).float().div(255)[None, None].cuda()
        with torch.no_grad():
            _, _, de = net.extract(x, max_kp=a.kp, rel_power=0 if net.use_rel else 1.0)[0]
        per_img.append(np.packbits((de.cpu().numpy() > 0).astype(np.uint8), axis=1))
    X = np.concatenate(per_img)
    print("descriptors", X.shape, "from", len(files), "training-pool frames", flush=True)

    K, L = 10, 6
    nodes = [dict(id=0, parent=0, desc=None)]          # root
    frontier = [(0, np.arange(len(X)), 0)]
    leaves = []
    while frontier:                                     # breadth-first: parents get smaller ids
        nxt = []
        for nid, idx, lvl in frontier:
            groups, C = kmajority(X[idx], K, rng=rng)
            for g, c in zip(groups, C):
                cid = len(nodes)
                nodes.append(dict(id=cid, parent=nid, desc=c))
                if lvl + 1 < L and len(g) > 1:
                    nxt.append((cid, idx[g], lvl + 1))
                else:
                    leaves.append(cid)
        frontier = nxt
        print("level done, nodes", len(nodes), flush=True)
    leaf_set = set(leaves)
    children = {}
    for n in nodes[1:]:
        children.setdefault(n["parent"], []).append(n["id"])
    D = np.stack([n["desc"] if n["desc"] is not None else np.zeros(32, np.uint8) for n in nodes])

    def word(b):
        node = 0
        while node in children:
            ch = children[node]
            node = ch[int(ham(b[None], D[ch])[0].argmin())]
        return node
    # IDF over training images (as DBoW3: log(N / n_i))
    df = {}
    for p in per_img:
        for w in {word(b) for b in p}:
            df[w] = df.get(w, 0) + 1
    N = len(per_img)
    wid = {n: i for i, n in enumerate(sorted(leaf_set))}
    with gzip.open(a.out, "wt") as h:
        h.write("%YAML:1.0\n---\nvocabulary:\n   k: 10\n   L: 6\n   scoringType: 0\n   weightingType: 0\n   nodes:\n")
        for n in nodes[1:]:
            w = float(np.log(N / df[n["id"]])) if n["id"] in leaf_set and n["id"] in df else (float(np.log(N)) if n["id"] in leaf_set else 0.0)
            bits = " ".join(map(str, np.unpackbits(n["desc"]).tolist()))
            h.write(f"      - {{ nodeId:{n['id']}, parentId:{n['parent']}, weight:{w!r},\n          descriptor:dbw3 0 256 {bits}  }}\n")
        h.write("   words:\n")
        for n, i in sorted(wid.items(), key=lambda t: t[1]):
            h.write(f"      - {{ wordId:{i}, nodeId:{n} }}\n")
    print("wrote", a.out, "nodes", len(nodes) - 1, "words", len(wid), flush=True)


if __name__ == "__main__":
    main()
