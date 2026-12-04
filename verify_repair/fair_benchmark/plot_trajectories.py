#!/usr/bin/env python3
"""Top-down trajectories (GT vs DROID vs ours), each Sim(3)-aligned to GT (LSQ, as in the metric) -> docs/figures."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import RESULTS, SeqInput, read_tum
from evaluate import umeyama

CASES = [("SmokeRoom_s2", "run_01"), ("LVS_TempleMedium_mid", "run_01"), ("LVS_ForestMedium_none", "run_01"),
         ("LVS_TempleMedium_dense", "run_01"), ("LVS_TempleLong_dense", "run_01")]
M = [("droid", "DROID-SLAM", "#d62728"), ("mmRY_gs", "ours", "#1f77b4")]
fig, axes = plt.subplots(1, len(CASES), figsize=(4.2 * len(CASES), 4.2))
for ax, (s, r) in zip(axes, CASES):
    q = SeqInput.load(s); G = q.gt()[:, 1:4]
    # plane = the two GT axes with the largest spread
    ax_idx = np.argsort(-G.std(0))[:2]
    ax.plot(G[:, ax_idx[0]], G[:, ax_idx[1]], color="k", lw=2, label="GT")
    for m, lab, col in M:
        t, X, _ = read_tum(RESULTS / s / m / r / "trajectory_final.txt")
        if len(X) != len(G):
            continue
        c, R, tr = umeyama(X, G)
        A = c * X @ R.T + tr
        ax.plot(A[:, ax_idx[0]], A[:, ax_idx[1]], color=col, lw=1.2, label=lab)
    ax.set_title(f"{s} ({r})", fontsize=9); ax.set_aspect("equal", "datalim"); ax.tick_params(labelsize=7)
axes[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig("/scratch/hanvitha/SLAM_Benchmark/docs/figures/trajectories_final.png", dpi=130)
print("saved")
