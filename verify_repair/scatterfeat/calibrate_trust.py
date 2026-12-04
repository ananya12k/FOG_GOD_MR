#!/usr/bin/env python3
"""Calibrate trust thresholds on the SmokeRoom TRAIN fold only (source frames >= 7200).

  tau_match : trust level that keeps 95% of geometrically correct LightGlue matches (ONNX gate)
  tau       : trust threshold with best balanced accuracy for correct (<2px) vs wrong (>4px)
              matches w.r.t. the GT epipolar geometry (trusted keypoint / triangulation gate)
  kf_min    : 25% of the median number of trusted keypoints in train-fold CLEAR frames
Writes runs/<run>/trust_calibration.json
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/scratch/hanvitha/SLAM_Benchmark/fair_benchmark")
from common import SeqInput  # noqa: E402
from evaluate import visibility_classes  # noqa: E402
from eval_pairs import pose, epi_dist  # noqa: E402
from model import ScatterPoint  # noqa: E402
from lightglue import LightGlue  # noqa: E402

ONNX = "/scratch/hanvitha/SLAM_Benchmark/Rover-SLAM/onnxmodel/superpoint.onnx"
ROOT = Path("/scratch/hanvitha/SLAM_Benchmark/scatterfeat")


def main():
    run = sys.argv[1]
    dev = "cuda"
    a = json.loads((ROOT / "runs" / run / "args.json").read_text())
    net = ScatterPoint(ONNX, use_stem=not a["no_stem"], use_film=not a["no_film"], use_rel=not a["no_rel"],
                       use_sin=a.get("sin", False)).to(dev).eval()
    net.load_state_dict(torch.load(ROOT / "runs" / run / "last.pt", map_location=dev))
    lg = LightGlue(features="superpoint").to(dev).eval()
    seq = SeqInput.load("SmokeRoom_s1")
    gt = seq.gt()
    lab = seq.labels()
    src = lab.source_index.values
    cls = visibility_classes(lab, seq.meta["fps"])
    c = seq.calib
    K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])
    rng = np.random.default_rng(0)

    def feats(i):
        g = cv2.imread(seq.images[i], 0)
        g = cv2.resize(g, (480, 294), interpolation=cv2.INTER_AREA)          # Rover's input size
        x = torch.from_numpy(g).float().div(255)[None, None].to(dev)
        with torch.no_grad():
            d = net.dense(x)
            kp, _, de = net.extract(x, rel_power=0)[0]
            gr = (kp + 0.5) / torch.tensor([480, 294], device=dev) * 2 - 1
            tr = F.grid_sample(d["rel"], gr[None, None], align_corners=False)[0, 0, 0]
        return kp, de, tr

    trust, label = [], []
    idx = [i for i in range(len(src) - 6) if src[i] >= 7200]
    for i in rng.choice(idx, 400, replace=False):
        j = i + 6
        T = np.linalg.inv(pose(gt[j])) @ pose(gt[i])
        if np.linalg.norm(T[:3, 3]) < 0.08:
            continue
        ka, da, ta = feats(i)
        kb, db, tb = feats(j)
        if len(ka) < 8 or len(kb) < 8:
            continue
        size = torch.tensor([[480, 294]], device=dev)
        with torch.no_grad():
            m = lg({"image0": dict(keypoints=ka[None], descriptors=da[None], image_size=size),
                    "image1": dict(keypoints=kb[None], descriptors=db[None], image_size=size)})["matches"][0]
        if len(m) == 0:
            continue
        s = 640 / 480  # back to the 640-wide calibration for the epipolar check
        ed = epi_dist(ka[m[:, 0]].cpu().numpy() * s, kb[m[:, 1]].cpu().numpy() * s, K, T)
        tmin = torch.minimum(ta[m[:, 0]], tb[m[:, 1]]).cpu().numpy()
        sel = (ed < 2) | (ed > 4)
        trust += list(tmin[sel]); label += list((ed < 2)[sel])
    trust, label = np.array(trust), np.array(label)
    tau_match = float(np.quantile(trust[label], 0.05))
    grid = np.linspace(0.05, 0.99, 95)
    bacc = [0.5 * ((trust[label] >= t).mean() + (trust[~label] < t).mean()) for t in grid]
    tau = float(grid[int(np.argmax(bacc))])
    counts = []
    for i in [k for k in range(len(src)) if src[k] >= 7200 and cls[k] == 0][::20]:
        _, _, t = feats(i)
        counts.append(int((t >= tau).sum().item()))
    kf_min = int(0.25 * np.median(counts))
    out = dict(tau_match=tau_match, tau=tau, kf_min=kf_min, balanced_acc=float(max(bacc)),
               n_matches=int(len(label)), pos_rate=float(label.mean()),
               trust_pos_median=float(np.median(trust[label])), trust_neg_median=float(np.median(trust[~label])),
               clear_trusted_median=float(np.median(counts)), data="SmokeRoom train fold (source >= 7200) only")
    (ROOT / "runs" / run / "trust_calibration.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
