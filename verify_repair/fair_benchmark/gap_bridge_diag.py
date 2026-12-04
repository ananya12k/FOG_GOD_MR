#!/usr/bin/env python3
"""Diagnostic (GT used only to MEASURE): what information about the motion exists inside GapSLAM's blind interval?
Compares in-gap pose error of bridging strategies, with everything outside the gap identical (ffY_gs):
  linear  : current (linear position, slerp rotation)
  hermite : cubic Hermite position matching boundary velocities (smooth-motion prior), slerp rotation
  droid   : DROID's own in-gap motion, rotation drift and log-scale interpolated between the two boundary
            corrections, closure error distributed linearly (shape from DROID, ends fixed)
Also: DROID per-step rotation error inside vs outside the gap."""
import json, sys
import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp
from common import RESULTS, SeqInput, read_tum
from evaluate import key, umeyama

def load(seq, m, r):
    t, X, Q = read_tum(RESULTS / seq / m / r / "trajectory_final.txt"); return t, X, Rot.from_quat(Q).as_matrix()

def bridges(seq, r, src="ffY_gs", base="ffY"):
    meta = json.load(open(RESULTS / seq / src / r / "run_meta.json"))
    if "gap_blend" not in meta: return None
    g0, g1 = meta["gap_blend"]; s = meta["sim3_scale"]
    t, P2, R2 = load(seq, src, r); _, P, R = load(seq, base, r)
    N = len(P2); a0, a1 = g0 - 1, min(g1 + 1, N - 1)
    out = {"linear": (P2.copy(), R2.copy())}
    # hermite
    L = a1 - a0; v0 = (P2[a0] - P2[a0 - 5]) / 5; v1 = (P2[min(a1 + 5, N - 1)] - P2[a1]) / 5
    PH = P2.copy()
    for k in range(g0, g1 + 1):
        u = (k - a0) / L; h00 = 2*u**3 - 3*u**2 + 1; h10 = u**3 - 2*u**2 + u; h01 = -2*u**3 + 3*u**2; h11 = u**3 - u**2
        PH[k] = h00 * P2[a0] + h10 * L * v0 + h01 * P2[a1] + h11 * L * v1
    out["hermite"] = (PH, R2.copy())
    # droid-shape deformation
    C0 = R2[a0] @ R[a0].T; C1 = R2[a1] @ R[a1].T
    sl = Slerp([0, 1], Rot.from_matrix(np.stack([C0, C1])))
    ls0, ls1 = 0.0, np.log(s)
    PD, RD = P2.copy(), R2.copy()
    cur = P2[a0].copy(); pts = [cur.copy()]
    for k in range(a0, a1):
        u = (k - a0) / L; C = sl(u).as_matrix(); sc = np.exp((1 - u) * ls0 + u * ls1)
        cur = cur + sc * C @ (P[k + 1] - P[k]); pts.append(cur.copy())
        RD[k + 1] = sl((k + 1 - a0) / L).as_matrix() @ R[k + 1]
    pts = np.array(pts); err = P2[a1] - pts[-1]
    for i, k in enumerate(range(a0, a1 + 1)):
        PD[k] = pts[i] + err * (i / L)
    RD[a1] = R2[a1]
    out["droid"] = (PD, RD)
    return out, g0, g1, t

for seq in sys.argv[1:]:
    q = SeqInput.load(seq); gt = q.gt(); Gk = dict(zip(key(gt[:, 0]), gt[:, 1:4]))
    GR = dict(zip(key(gt[:, 0]), Rot.from_quat(gt[:, 4:8]).as_matrix())) if gt.shape[1] >= 8 else None
    for r in ["run_01", "run_02", "run_03"]:
        res = bridges(seq, r)
        if res is None: print(seq, r, "no gap correction"); continue
        out, g0, g1, t = res; ks = key(t); sel = np.array([k in Gk for k in ks])
        G = np.stack([Gk[k] for k in ks[sel]]); idx = np.flatnonzero(sel); ing = (idx >= g0) & (idx <= g1)
        line = f"{seq} {r} gap {g0}-{g1} (GT frames in gap {ing.sum()}):"
        for name, (Pv, Rv) in out.items():
            c, Ra, tr = umeyama(Pv[sel], G); A = c * Pv[sel] @ Ra.T + tr; e = np.linalg.norm(A - G, axis=1)
            line += f" | {name}: gap med {np.median(e[ing]):.2f} m, <1m {np.mean(e[ing] < 1):.2f}, all <1m {np.mean(e < 1):.3f}"
        print(line, flush=True)
    # DROID rotation reliability inside vs outside (run_01)
    if GR is not None:
        res = bridges(seq, "run_01")
        if res:
            _, g0, g1, t = res; _, _, Rd = load(seq, "droid", "run_01"); ks = key(t)
            ins, outs = [], []
            for k in range(len(ks) - 3):
                if ks[k] in GR and ks[k + 3] in GR:
                    e = np.degrees(Rot.from_matrix((Rd[k].T @ Rd[k + 3]).T @ (GR[ks[k]].T @ GR[ks[k + 3]])).magnitude())
                    (ins if g0 <= k <= g1 else outs).append(e)
            print(f"  DROID 3-frame rotation error: inside gap med {np.median(ins):.2f} deg (n={len(ins)}), outside {np.median(outs):.2f} deg")
