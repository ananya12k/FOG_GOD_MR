#!/usr/bin/env python3
"""Relocalisation proxy on the HELD-OUT fold (SmokeRoom source < 7200): place recognition with
DBoW (Rover's binarisation, TF-IDF, L1 score). Query = every 3rd frame; database = all frames
more than 5 s away; correct if the best-scoring frame is within 2 m of the query (GT)."""
import json
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, "/scratch/hanvitha/SLAM_Benchmark/fair_benchmark")
from common import SeqInput  # noqa: E402
from evaluate import visibility_classes  # noqa: E402
from model import ScatterPoint  # noqa: E402
RUNS_DIR = __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "runs")  # FogFeat checkpoints: verify_repair/scatterfeat/runs/<name>/last.pt

ONNX = "/scratch/hanvitha/SLAM_Benchmark/Rover-SLAM/onnxmodel/superpoint.onnx"
VOC = "vocab_tmp/"
POP = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1).astype(np.int32)


def load_voc(f):
    V = np.load(f)
    nid, par = V["nid"], V["par"]
    row = {int(n): i for i, n in enumerate(nid)}
    ch = np.full((len(nid), 10), -1, np.int64)
    cnt, rc = {}, []
    for i, p in enumerate(par):
        p = int(p)
        if p == 0:
            rc.append(i)
        else:
            r = row[p]
            c = cnt.get(r, 0)
            ch[r, c] = i
            cnt[r] = c + 1
    root = np.full(10, -1)
    root[:len(rc)] = rc
    return dict(ch=ch, root=root, desc=V["desc"], w=V["w"])


def leaves(V, B):
    cur = np.tile(V["root"], (len(B), 1))
    node = np.full(len(B), -1)
    for _ in range(6):
        valid = cur >= 0
        alive = valid.any(1)
        if not alive.any():
            break
        d = POP[np.bitwise_xor(V["desc"][np.maximum(cur, 0)], B[:, None, :])].sum(-1)
        d[~valid] = 10 ** 6
        pick = cur[np.arange(len(B)), d.argmin(1)]
        node = np.where(alive, pick, node)
        nxt = V["ch"][np.maximum(node, 0)]
        cur = np.where(alive[:, None], nxt, -1)
    return node


def bow(V, B):
    v = {}
    for k in leaves(V, B):
        v[k] = v.get(k, 0.0) + V["w"][k]
    s = sum(v.values()) or 1.0
    return {k: x / s for k, x in v.items()}


def score(a, b):
    return 1 - 0.5 * sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b))


def main():
    sp = ScatterPoint(ONNX, use_stem=False, use_film=False, use_rel=False).cuda().eval()
    ours = ScatterPoint(ONNX, use_stem=False, use_film=False, use_rel=True, use_sin=True).cuda().eval()
    ours.load_state_dict(torch.load(f"{RUNS_DIR}/scatterpoint_v5/last.pt"))
    seq = SeqInput.load("SmokeRoomA_s2")
    gt = seq.gt()
    cls = visibility_classes(seq.labels(), seq.meta["fps"])
    idx = np.arange(0, len(gt), 3)

    def feat(net, i):
        g = cv2.resize(cv2.imread(seq.images[i], 0), (480, 294), interpolation=cv2.INTER_AREA)
        with torch.no_grad():
            _, _, de = net.extract(torch.from_numpy(g).float().div(255)[None, None].cuda(), max_kp=300, rel_power=0)[0]
        return np.packbits((de.cpu().numpy() > 0).astype(np.uint8), axis=1)

    Fs = {i: feat(sp, i) for i in idx}
    Fo = {i: feat(ours, i) for i in idx}
    Vold, Vnew = load_voc(VOC + "voc.npz"), load_voc(VOC + "voc_v5.npz")
    t = gt[:, 0]
    for name, F, V in [("SuperPoint + original vocab", Fs, Vold), ("ScatterPoint + original vocab", Fo, Vold),
                       ("ScatterPoint + NEW vocab", Fo, Vnew)]:
        bv = {i: bow(V, F[i]) for i in idx}
        res = {0: [], 1: [], 2: []}
        for q in idx:
            cand = [j for j in idx if abs(t[j] - t[q]) > 5.0]
            best = max(cand, key=lambda j: score(bv[q], bv[j]))
            res[int(cls[q])].append(np.linalg.norm(gt[best, 1:4] - gt[q, 1:4]) < 2.0)
        print(f"{name:31s} recall@1 (<2 m): clear {np.mean(res[0]):.3f} (n={len(res[0])})  "
              f"haze/smoke {np.mean(res[1]):.3f} (n={len(res[1])})  "
              f"dense {np.mean(res[2]) if res[2] else float('nan'):.3f} (n={len(res[2])})", flush=True)


if __name__ == "__main__":
    main()
