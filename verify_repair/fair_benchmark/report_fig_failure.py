#!/usr/bin/env python3
"""Fig: DROID fails by rare, sudden events (GT used only to measure). (a) LVS TempleShort mid: per-step direction
error; (b) SmokeRoom s2: DROID/GT step-length ratio over time, with the blind interval shaded."""
import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as Rot
from common import RESULTS, SeqInput, read_tum
from evaluate import key, umeyama
OUT = "/scratch/hanvitha/SLAM_Benchmark/docs/report"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.2))
def assoc(seq, m, r):
    q = SeqInput.load(seq); gt = q.gt(); G = dict(zip(key(gt[:, 0]), gt[:, 1:]))
    t, X, Q = read_tum(RESULTS / seq / m / r / "trajectory_final.txt"); ks = key(t)
    sel = [i for i, k in enumerate(ks) if k in G]
    return X[sel], Rot.from_quat(Q[sel]).as_matrix(), np.stack([G[ks[i]][:3] for i in sel]), Rot.from_quat(np.stack([G[ks[i]][3:7] for i in sel])).as_matrix(), np.array(sel)
X, R, Gx, GR, _ = assoc("LVS_TempleShort_mid", "droid", "run_01")
e = []
for k in range(len(X) - 1):
    d = R[k].T @ (X[k + 1] - X[k]); g = GR[k].T @ (Gx[k + 1] - Gx[k])
    e.append(np.degrees(np.arccos(np.clip(d @ g / (np.linalg.norm(d) * np.linalg.norm(g) + 1e-12), -1, 1))))
e = np.array(e)
ax[0].plot(e, color="#8c8c8c", lw=0.8); ax[0].set_yscale("log"); ax[0].set_ylim(0.05, 200)
ax[0].set_xlabel("frame"); ax[0].set_ylabel("DROID step direction error (deg)")
ax[0].set_title(f"(a) LVS TempleShort mid: median {np.median(e):.2f}°, {np.sum(e > 30)} steps > 30°", fontsize=7.5)
X, R, Gx, GR, sel = assoc("SmokeRoom_s2", "droid", "run_01")
g0, g1 = json.load(open(RESULTS / "SmokeRoom_s2/ffY_gs/run_01/run_meta.json"))["gap_blend"]
W = 25; li = []; idx = []
for k in range(0, len(X) - W, 5):
    a = np.linalg.norm(np.diff(X[k:k + W + 1], axis=0), axis=1).sum(); b = np.linalg.norm(np.diff(Gx[k:k + W + 1], axis=0), axis=1).sum()
    if b > 0.05: li.append(a / b); idx.append(sel[k])
li = np.array(li); li /= np.median(li[np.array(idx) < g0])
ax[1].axvspan(g0, g1, color="#fde3d3", lw=0, label="blind interval (no verifiable geometry)")
ax[1].plot(idx, li, color="#8c8c8c", lw=0.9, label="DROID")
ax[1].set_yscale("log"); ax[1].set_xlabel("frame"); ax[1].set_ylabel("DROID / true path length (norm.)")
ax[1].set_title("(b) SmokeRoom s2 (real smoke): silent scale break", fontsize=7.5); ax[1].legend(fontsize=6, frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(f"{OUT}/f_failure.png", dpi=200); print("ok")
