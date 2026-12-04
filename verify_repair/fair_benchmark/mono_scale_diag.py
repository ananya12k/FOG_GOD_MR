#!/usr/bin/env python3
"""DIAGNOSIS ONLY (GT used to measure): is a pretrained metric-depth network a drift-free scale sensor in fog?

Per step k -> k+1 we compare three step lengths:
  L_true  : from GT poses
  L_droid : from DROID's trajectory (run_01), its own arbitrary scale
  L_mono  : images + a pretrained network only: triangulate the verified matches of (k, k+1) with the image-only
            relative pose and a UNIT baseline (depths z_unit in camera k); the metric-depth network predicts depths
            D at the same pixels; L_mono = median(D / z_unit).
A constant bias of either does not matter (global Sim(3) alignment absorbs it); what matters is the VARIATION of
log(L/L_true) along the sequence (drift, jumps). Also caches the depth maps (inputs/<seq>/mono_depth_<m>.npz) so the
method can use them later (image-only, pretrained prior).
Usage: mono_scale_diag.py <outdoor|indoor> <cache.npz or LOWO> seq...
"""
import sys

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

from common import RESULTS, SeqInput, read_tum
from verified_scale import depth_in_first, rel_pose

MODELS = {"outdoor": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf",
          "indoor": "depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf"}


def mono_depths(seq, which, dev="cuda"):
    out = seq.root / f"mono_depth_{which}.npz"
    if out.exists():
        z = np.load(out); return [z[f"d{k}"].astype(np.float32) for k in range(len(seq.images))]
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    proc = AutoImageProcessor.from_pretrained(MODELS[which])
    net = AutoModelForDepthEstimation.from_pretrained(MODELS[which]).to(dev).eval().half()
    D = []
    for p in seq.images:
        im = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        with torch.no_grad():
            inp = proc(images=[im], return_tensors="pt").to(dev)
            d = net(pixel_values=inp["pixel_values"].half()).predicted_depth.float()
            d = torch.nn.functional.interpolate(d[None], size=im.shape[:2], mode="bilinear")[0, 0].cpu().numpy()
        D.append(d)
    np.savez_compressed(out, **{f"d{k}": d.astype(np.float16) for k, d in enumerate(D)})
    return D


def main(which, cache, seqs):
    rows = []
    for s in seqs:
        q = SeqInput.load(s); g = q.gt(); G = g[:, 1:4]
        c = q.calib; K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])
        cn = cache
        if cache == "LOWO":
            w = s.split("_")[1].replace("Short", "").replace("Medium", "").replace("Long", "")
            cn = f"tri_matches_aliked_ff_no{w}.npz"
        z = np.load(q.root / cn)
        t, X, Q = read_tum(RESULTS / s / "droid/run_01/trajectory_final.txt")
        D = mono_depths(q, which)
        N = min(len(G), len(X))
        lt, ld, lm = [], [], []
        for k in range(N - 1):
            m = z[f"m_{k}_1"]
            if len(m) < 12:
                continue
            p0 = z[f"kp_{k}"][m[:, 0]].astype(np.float64); p1 = z[f"kp_{k + 1}"][m[:, 1]].astype(np.float64)
            r = rel_pose(p0, p1, K)
            if r is None:
                continue
            Rr, tt, ok = r
            zz, par, okz = depth_in_first(Rr, tt / np.linalg.norm(tt), p0[ok], p1[ok], K)
            sel = okz & (par > 1.0)
            if sel.sum() < 8:
                continue
            u = np.clip(p0[ok][sel].round().astype(int), 0, [D[k].shape[1] - 1, D[k].shape[0] - 1])
            dm = D[k][u[:, 1], u[:, 0]]
            Lm = float(np.median(dm / zz[sel]))
            Lt = float(np.linalg.norm(G[k + 1] - G[k])); Ld = float(np.linalg.norm(X[k + 1] - X[k]))
            if Lt < 1e-3 or Ld < 1e-9:
                continue
            lt.append(Lt); ld.append(Ld); lm.append(Lm)
        lt, ld, lm = map(np.array, (lt, ld, lm))
        ed = np.log(ld / lt); em = np.log(lm / lt)
        ed -= np.median(ed); em -= np.median(em)
        # slow drift: rolling median over 15 steps (what accumulates into trajectory error)
        def roll(e):
            return np.array([np.median(e[max(0, i - 7): i + 8]) for i in range(len(e))])
        rows.append(dict(seq=s, n=len(lt), droid_mad=float(np.median(np.abs(ed))), mono_mad=float(np.median(np.abs(em))),
                         droid_drift=float(np.std(roll(ed))), mono_drift=float(np.std(roll(em))),
                         droid_p90=float(np.percentile(np.abs(ed), 90)), mono_p90=float(np.percentile(np.abs(em), 90))))
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
    import pandas as pd
    P = pd.DataFrame(rows); print(P.round(3).to_string()); P.to_csv(f"logs/mono_scale_diag_{which}.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
