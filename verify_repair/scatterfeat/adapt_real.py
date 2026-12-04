#!/usr/bin/env python3
"""Real-smoke geometric adaptation of the scene-consistency (reliability) head.

Uses ONLY the training fold of SmokeRoom (source frames >= 7200); the test fold
(2772-7199) is never seen. Supervision comes from GT poses, not from any teacher:
for a real smoky pair (i, j), keypoints matched by the frozen LightGlue are
  positive  if the match lies < 2 px from the GT epipolar line,
  negative  if it lies > 4 px from it   (contaminating match: smoke texture, glow, noise).
Only the reliability head is trained; descriptors stay frozen, so the network
remains in SuperPoint space (LightGlue / Rover-SLAM compatible).
"""
import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/scratch/hanvitha/SLAM_Benchmark/fair_benchmark")
from common import SeqInput  # noqa: E402
from model import ScatterPoint  # noqa: E402
from eval_pairs import pose, epi_dist  # noqa: E402
from lightglue import LightGlue  # noqa: E402

ONNX = "/scratch/hanvitha/SLAM_Benchmark/Rover-SLAM/onnxmodel/superpoint.onnx"
ROOT = Path("/scratch/hanvitha/SLAM_Benchmark/scatterfeat")
TRAIN_MIN_SRC = 7200


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="run dir of a model with a reliability head")
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--pairs-per-step", type=int, default=4)
    a = ap.parse_args()
    torch.manual_seed(0); random.seed(0); np.random.seed(0)
    dev = "cuda"
    base = ROOT / "runs" / a.base
    args = json.loads((base / "args.json").read_text())
    net = ScatterPoint(ONNX, use_stem=not args["no_stem"], use_film=not args["no_film"], use_rel=not args["no_rel"],
                       stem_version=args.get("stem_version", 2), use_sin=args.get("sin", False)).to(dev)
    net.load_state_dict(torch.load(base / "last.pt", map_location=dev))
    assert net.use_rel, "base model needs a reliability head"
    for n, p in net.named_parameters():
        p.requires_grad_(n.startswith("rel."))
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=3e-4)
    lg = LightGlue(features="superpoint").to(dev).eval()

    seq = SeqInput.load("SmokeRoom_s1")
    gt = seq.gt()
    src = seq.labels().source_index.values
    c = seq.calib
    K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])
    idx = np.where(src >= TRAIN_MIN_SRC)[0]
    pairs = []
    for i in idx:
        for k in (3, 6, 12):
            j = i + k
            if j < len(gt) and src[j] >= TRAIN_MIN_SRC:
                T = np.linalg.inv(pose(gt[j])) @ pose(gt[i])
                if np.linalg.norm(T[:3, 3]) > 0.08:
                    pairs.append((i, j, T))
    print("train pairs", len(pairs), "from source frames >=", TRAIN_MIN_SRC, flush=True)
    imgs = {}

    def load(i):
        if i not in imgs:
            g = cv2.imread(seq.images[i], cv2.IMREAD_GRAYSCALE)
            imgs[i] = torch.from_numpy(g).float().div(255)[None, None].to(dev)
        return imgs[i]

    out = ROOT / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(args, adapted_from=a.base, real_adaptation="SmokeRoom source frames >= 7200 (test fold 2772-7199 unseen)")
    (out / "args.json").write_text(json.dumps(meta, indent=2))
    log = (out / "log.jsonl").open("w")
    for step in range(a.steps):
        loss_t, npos, nneg, nb = 0.0, 0, 0, 0
        opt.zero_grad()
        for (i, j, T) in random.sample(pairs, a.pairs_per_step):
            xa, xb = load(i), load(j)
            with torch.no_grad():
                (ka, _, da), = net.extract(xa, max_kp=1024, rel_power=0)
                (kb, _, db), = net.extract(xb, max_kp=1024, rel_power=0)
                if len(ka) < 8 or len(kb) < 8:
                    continue
                size = torch.tensor([[xa.shape[-1], xa.shape[-2]]], device=dev)
                m = lg({"image0": dict(keypoints=ka[None], descriptors=da[None], image_size=size),
                        "image1": dict(keypoints=kb[None], descriptors=db[None], image_size=size)})["matches"][0]
                if len(m) < 4:
                    continue
                ed = epi_dist(ka[m[:, 0]].cpu().numpy().astype(np.float64), kb[m[:, 1]].cpu().numpy().astype(np.float64), K, T)
                pos, neg = ed < 2.0, ed > 4.0
                sel = torch.from_numpy(pos | neg).to(dev)
                lab = torch.from_numpy(pos.astype(np.float32)).to(dev)[sel]
            if sel.sum() == 0:
                continue
            d = net.dense(xa)
            kp = ka[m[:, 0]][sel]
            H, W = xa.shape[-2:]
            g = (kp + 0.5) / torch.tensor([W, H], device=dev) * 2 - 1
            r = F.grid_sample(d["rel"], g[None, None], align_corners=False)[0, 0, 0].clamp(1e-4, 1 - 1e-4)
            w = torch.where(lab > 0.5, 0.5 / max(lab.mean().item(), 1e-3), 0.5 / max(1 - lab.mean().item(), 1e-3))
            loss = (F.binary_cross_entropy(r, lab, reduction="none") * w).mean()
            (loss / a.pairs_per_step).backward()
            loss_t += loss.item(); npos += int(pos.sum()); nneg += int(neg.sum()); nb += 1
        opt.step()
        if step % 20 == 0:
            rec = dict(step=step, loss=loss_t / max(nb, 1), pos=npos, neg=nneg)
            log.write(json.dumps(rec) + "\n"); log.flush()
            if step % 100 == 0:
                print(rec, flush=True)
    torch.save(net.state_dict(), out / "last.pt")
    print("done", a.steps, flush=True)


if __name__ == "__main__":
    main()
