#!/usr/bin/env python3
"""Map figures: DROID-SLAM's own map vs the same per-keyframe depth placed with OUR poses (local scale from our
trajectory), both Sim(3)-aligned to ground truth for display. Usage: render_maps.py OUT.png METHOD SEQ [SEQ ...]"""
import sys, json, numpy as np
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as Rot
from common import RESULTS, SeqInput, read_tum
from evaluate import key, umeyama
OUT, METHOD, SEQS = sys.argv[1], sys.argv[2], sys.argv[3:]
NAMES = {"SmokeRoom_s2": "SmokeRoom, real smoke", "LVS_ForestMedium_light": "LVS Forest, light fog",
         "LVS_TempleShort_mid": "LVS Temple, mid fog"}

def poses(path, ks_all):
    t, X, Q = read_tum(path); d = dict(zip(key(t), range(len(t))))
    idx = np.array([d.get(k, -1) for k in ks_all]); ok = idx >= 0
    P = np.full((len(ks_all), 3), np.nan); R = np.full((len(ks_all), 3, 3), np.nan)
    P[ok] = X[idx[ok]]; R[ok] = Rot.from_quat(Q[idx[ok]]).as_matrix(); return P, R

def local_scale(A, B, kf, w=15):
    """path length of A over path length of B around frame kf"""
    a, b = A[max(0, kf - w):kf + w + 1], B[max(0, kf - w):kf + w + 1]
    la, lb = np.nansum(np.linalg.norm(np.diff(a, axis=0), axis=1)), np.nansum(np.linalg.norm(np.diff(b, axis=0), axis=1))
    return la / lb if lb > 1e-9 else np.nan

def build(seq):
    q = SeqInput.load(seq); ks = key(q.timestamps); gt = q.gt(); G = dict(zip(key(gt[:, 0]), gt[:, 1:4]))
    z = np.load(f"maps/{seq}/droid_map.npz"); kf, pc, mk = z["kf"], z["pts_c"], z["mask"]
    Pd, Rd = poses(Path(f"maps/{seq}/trajectory_final.txt"), ks)
    Po, Ro = poses(RESULTS / seq / METHOD / "run_01" / "trajectory_final.txt", ks)
    out = {}
    for name, P, Rm, scl in [("DROID-SLAM", Pd, Rd, None), ("ours", Po, Ro, True)]:
        sel = np.array([k in G for k in ks]) & np.isfinite(P[:, 0]); Gm = np.stack([G[k] for k in ks[sel]])
        fit = sel.copy()
        if seq.startswith("SmokeRoom"):                                   # same rule for both systems: fit on the frames before the smoke
            g0 = json.load(open(RESULTS / seq / "mmRY_gs" / "run_01" / "run_meta.json"))["gap_blend"][0]; fit[g0:] = False
        c, Ra, ta = umeyama(P[fit], np.stack([G[k] for k in ks[fit]]))    # display alignment to ground truth
        pts = []
        for i, f in enumerate(kf):
            if not np.isfinite(P[f, 0]): continue
            s = 1.0 if scl is None else local_scale(Po, Pd, f)            # our scale relative to DROID's depth
            if not np.isfinite(s): continue
            X = pc[i][mk[i]] * s; pts.append((X @ Rm[f].T + P[f]))
        X = np.concatenate(pts); X = c * X @ Ra.T + ta
        out[name] = (c * P[sel] @ Ra.T + ta, X)
    out["gt"] = Gm; return out

def view(ax, X, T, G, col, elev, azim, lim):
    rng = np.random.default_rng(0); X = X[rng.choice(len(X), min(len(X), 120000), replace=False)]
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], s=0.08, c="#2b2f3a", alpha=0.35, linewidths=0, rasterized=True)
    ax.plot(G[:, 0], G[:, 1], G[:, 2], color="black", lw=0.7, ls="--")
    lo_, hi_ = np.array([l[0] for l in lim]), np.array([l[1] for l in lim]); T = T.copy()
    T[~np.all((T > lo_) & (T < hi_), axis=1)] = np.nan              # the part that leaves the scene is cut at the frame
    ax.plot(T[:, 0], T[:, 1], T[:, 2], color=col, lw=1.4)
    ax.view_init(elev=elev, azim=azim); ax.set_axis_off()
    (x0, x1), (y0, y1), (z0, z1) = lim; ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_zlim(z0, z1); ax.set_box_aspect((x1 - x0, y1 - y0, max(z1 - z0, 0.15 * (x1 - x0))), zoom=1.22)

data = {s: build(s) for s in SEQS}
fig = plt.figure(figsize=(7.0, 1.6 * len(SEQS) + 0.1))
for r, s in enumerate(SEQS):
    d = data[s]; mu = d["gt"].mean(0); _, _, Vt = np.linalg.svd(d["gt"] - mu, full_matrices=False)
    if np.linalg.det(Vt) < 0: Vt[2] *= -1                                # right-handed; third axis = least spread = vertical
    d = {k: (((v[0] - mu) @ Vt.T, (v[1] - mu) @ Vt.T) if isinstance(v, tuple) else (v - mu) @ Vt.T) for k, v in d.items()}
    G = d["gt"]; lo, hi = G.min(0), G.max(0); pad = 0.12 * (hi - lo).max()
    lim = [(lo[i] - pad, hi[i] + pad) for i in range(3)]
    for c, (name, col, elev, azim, ttl) in enumerate([("DROID-SLAM", "#d1495b", 35, -60, "DROID-SLAM, oblique"), ("DROID-SLAM", "#d1495b", 89, -90, "DROID-SLAM, top"),
                                                      ("ours", "#2f7fd8", 35, -60, "ours, oblique"), ("ours", "#2f7fd8", 89, -90, "ours, top")]):
        ax = fig.add_subplot(len(SEQS), 4, 4 * r + c + 1, projection="3d"); T, X = d[name]
        keep = np.all((X > np.array([l[0] for l in lim])) & (X < np.array([l[1] for l in lim])), axis=1)
        view(ax, X[keep], T, G, col, elev, azim, lim); ax.set_title(ttl if r == 0 else '', fontsize=7, pad=-8)
    fig.text(0.005, 1 - (r + 0.5) / len(SEQS), NAMES.get(s, s), fontsize=7, fontweight="bold", va="center", rotation=90)
fig.subplots_adjust(left=0.02, right=1, bottom=0, top=0.97, wspace=0, hspace=-0.12)
fig.savefig(OUT, dpi=220); print("wrote", OUT)
