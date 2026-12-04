#!/usr/bin/env python3
"""No-revisit scale correction across the obscured interval V by fusing image-only cues (our module, no GT):
  (1) ground-plane camera height before vs after V (ground_scale.py; absolute per side, no accumulation);
  (2) FogFeat triplet ratios chained through V (gap_scale.py field; conservative over long intervals).
Fusion in log space by inverse variance; the correction is applied when the fused change exceeds 1.3x and the
cues agree in sign. Steps inside V are rescaled progressively, steps after V by the full factor; rotations are
unchanged. Usage: scale_fuse.py --seq S --run R --src fs_vhs_s0Y --name fs_vhs_s0Yf --evid dSvhss0 [--fogcache ...]"""
import argparse, json, shutil
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from common import RESULTS, SeqInput, read_tum
from verified_repair import unobserved_interval
from ground_scale import heights
from gap_scale import field

ap = argparse.ArgumentParser()
ap.add_argument("--seq"); ap.add_argument("--run", default="run_01"); ap.add_argument("--src"); ap.add_argument("--name"); ap.add_argument("--evid")
a = ap.parse_args()
q = SeqInput.load(a.seq); src = RESULTS / a.seq / a.src / a.run
t, P, Qt = read_tum(src / "trajectory_final.txt"); Rw = Rot.from_quat(Qt).as_matrix(); N = len(P)
c = q.calib; K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])
V = unobserved_interval(q); info = dict(applied=False); Pn = P
if V is not None:
    g0, g1, _ = V; fps = 1 / np.median(np.diff(q.timestamps)); W = int(20 * fps)
    z = np.load(q.root / "tri_matches.npz")
    pre = heights(q, z, P, Rw, K, range(max(0, g0 - W), g0 - 5, 2)); post = heights(q, z, P, Rw, K, range(g1 + 5, min(N - 4, g1 + W), 2))
    cues = []
    if len(pre) >= 10 and len(post) >= 10:
        lg = float(np.log(np.median(pre) / np.median(post)))
        vg = 1.5 * (np.var(np.log(pre)) / len(pre) + np.var(np.log(post)) / len(post)) + 0.05
        cues.append(("ground", lg, vg))
    O = np.load(q.root / f"verified_ratios_{a.evid}.npy"); m = int(round(5 * fps))
    lo, hi = max(0, g0 - m), min(N - 1, g1 + m)
    cf, n, o = field(P, O, lo, hi)
    if n > 50:
        ca, _, _ = field(P, o[0::2], lo, hi); cb, _, _ = field(P, o[1::2], lo, hi)
        tot = lambda cc: float(np.mean(cc[hi - m // 2: hi]) - np.mean(cc[lo: lo + m // 2]))
        lt = tot(cf); vt = (tot(ca) - tot(cb)) ** 2 / 4 + 0.05 ** 2 * (g1 - g0)   # random walk: per-step ratio error ~0.05 (Table A4)
        cues.append(("fogfeat_chain", lt, vt))
    if cues:
        w = np.array([1 / v for _, _, v in cues]); lf = float(np.sum(w * np.array([l for _, l, _ in cues])) / w.sum())
        agree = len(set(np.sign([l for _, l, _ in cues if abs(l) > np.log(1.3)]))) <= 1
        ok = abs(lf) > np.log(1.3) and agree
        info = dict(V=[int(g0), int(g1)], cues=[dict(cue=k, log=round(l, 3), var=round(v, 3)) for k, l, v in cues], fused_log=round(lf, 3), factor=round(float(np.exp(lf)), 3), applied=bool(ok))
        if ok:
            sc = np.ones(N - 1); u = np.clip((np.arange(N - 1) - g0) / max(1, g1 - g0), 0, 1); sc = np.exp(lf * u)
            Pn = np.vstack([P[:1], P[:1] + np.cumsum(np.diff(P, axis=0) * sc[:, None], axis=0)])
out = RESULTS / a.seq / a.name / a.run
if out.exists(): shutil.rmtree(out)
out.mkdir(parents=True)
with open(out / "trajectory_final.txt", "w") as f:
    for ti, x, qq in zip(t, Pn, Qt): f.write(f"{ti:.9f} {x[0]:.9f} {x[1]:.9f} {x[2]:.9f} {qq[0]:.9f} {qq[1]:.9f} {qq[2]:.9f} {qq[3]:.9f}\n")
if (src / "frame_stats.csv").exists(): shutil.copy(src / "frame_stats.csv", out / "frame_stats.csv")
meta = json.loads((src / "run_meta.json").read_text()); meta.update(method=a.name, base=str(src), scale_fusion=info)
(out / "run_meta.json").write_text(json.dumps(meta, indent=1)); print(a.seq, a.run, info, flush=True)
