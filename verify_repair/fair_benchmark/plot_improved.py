#!/usr/bin/env python3
"""Top-down trajectories where ours (FogFeat, ffY_gs) improves on DROID: GT vs DROID vs ours, each Sim(3)-aligned
to GT over all frames (as in the metric). For each scene the run shown is the MEDIAN of the 3 runs of ours
(by success-AUC), and the DROID run with the same run id; titles give that run's AUC."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import RESULTS, SeqInput, read_tum
from evaluate import key, umeyama

import glob as _g
_D = pd.concat([pd.read_csv(f).assign(seq=f.split("/")[1]) for f in _g.glob(str(RESULTS / "LVS_*/per_run.csv")) if "__" not in f])
_T = _D.pivot_table(index="seq", columns="method", values="success_auc")
_top = (_T["fs_vhs_s0Y_gs"] - _T["droid"]).sort_values(ascending=False).index[:3].tolist()
CASES = ["SmokeRoom_s2", "SmokeRoom_s1", "SmokeRoomA_s2"] + _top
M = [("droid", "DROID-SLAM", "#c8553d"), ("fs_vhs_s0Y_gs", "ours (FogFeat)", "#2a6fdb")]
OUT = sys.argv[1] if len(sys.argv) > 1 else "/scratch/hanvitha/SLAM_Benchmark/docs/figures/trajectories_improved.png"
fig, axes = plt.subplots(2, 3, figsize=(15, 9.6))
for ax, s in zip(axes.ravel(), CASES):
    P = pd.read_csv(RESULTS / s / "per_run.csv")
    o = P[P.method == "fs_vhs_s0Y_gs"].sort_values("success_auc"); r = o.run.iloc[len(o) // 2]
    q = SeqInput.load(s); gt = q.gt(); Gk = dict(zip(key(gt[:, 0]), gt[:, 1:4]))
    pl = np.argsort(-gt[:, 1:4].std(0))[:2]
    ax.plot(gt[:, 1 + pl[0]], gt[:, 1 + pl[1]], color="#222222", lw=2.2, label="ground truth")
    ttl = []
    for m, lab, col in M:
        t, X, _ = read_tum(RESULTS / s / m / r / "trajectory_final.txt")
        ks = key(t); sel = [i for i, k in enumerate(ks) if k in Gk]
        X = X[sel]; G = np.stack([Gk[ks[i]] for i in sel])
        c, R, tr = umeyama(X, G); A = c * X @ R.T + tr
        ax.plot(A[:, pl[0]], A[:, pl[1]], color=col, lw=1.3, label=lab)
        auc = P[(P.method == m) & (P.run == r)].success_auc.iloc[0]
        ttl.append(f"{'DROID' if m == 'droid' else 'ours'} {auc:.2f}")
    ax.set_title(f"{s.replace('LVS_', 'LVS ')}  ({r})\nAUC: " + " | ".join(ttl), fontsize=10)
    ax.set_aspect("equal", "datalim"); ax.tick_params(labelsize=7); ax.grid(color="#e6e6e6", lw=0.6)
    ax.set_xlabel("m", fontsize=8)
axes[0, 0].legend(fontsize=9, loc="best")
fig.tight_layout(); fig.savefig(OUT, dpi=110); print("saved", OUT)
