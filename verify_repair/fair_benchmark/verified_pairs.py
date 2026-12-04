#!/usr/bin/env python3
"""Verified two-view models for every pair (a, a+d), d = 1..DMAX, from cached SP+LightGlue matches.

Per pair: E-RANSAC + cheirality -> (R, t_hat, inlier mask). Degeneracy by Torr's GRIC model selection
between the essential matrix (general motion, translation observable) and a homography (pure rotation /
planar scene / no parallax, translation NOT observable). Only pairs where E wins carry a translation
direction (and may be used for baseline-ratio observations); H-preferred pairs carry rotation only
(R from the homography's rotation part is not used, the pair simply gives no direction).

Output inputs/<seq>/verified_pairs.npz:  for key "<a>_<d>":  R (3x3), t (3), inl (k,2) int32 indices,
  plus array meta[(a, d, n_matches, n_inl, gric_E, gric_H, use_dir)]
Images only; no SLAM output, no GT.
"""
import sys

import cv2
import numpy as np

from common import SeqInput

DMAX = 4
SIGMA_PX = 1.0  # measurement noise used by GRIC (px); same scale as the RANSAC threshold


def gric(res2, d, k, n, r=4, sigma=SIGMA_PX):
    """Torr's GRIC: sum rho(e^2/sigma^2) + lambda1*d*n + lambda2*k, lambda1=log r, lambda2=log(r n)."""
    lam3 = 2.0
    rho = np.minimum(res2 / sigma ** 2, lam3 * (r - d))
    return float(rho.sum() + np.log(r) * d * n + np.log(r * n) * k)


def sampson2(E, p0, p1, Kinv):
    F = Kinv.T @ E @ Kinv
    x0 = np.c_[p0, np.ones(len(p0))]; x1 = np.c_[p1, np.ones(len(p1))]
    Fx0 = x0 @ F.T; Ftx1 = x1 @ F
    return (x1 * Fx0).sum(1) ** 2 / (Fx0[:, 0] ** 2 + Fx0[:, 1] ** 2 + Ftx1[:, 0] ** 2 + Ftx1[:, 1] ** 2 + 1e-12)


def transfer2(H, p0, p1):
    q = np.c_[p0, np.ones(len(p0))] @ H.T
    q = q[:, :2] / np.where(np.abs(q[:, 2:3]) < 1e-12, 1e-12, q[:, 2:3])
    return ((q - p1) ** 2).sum(1)


def pair_model(p0, p1, K, Kinv, min_pts=12):
    E, m = cv2.findEssentialMat(p0, p1, K, cv2.RANSAC, 0.999, SIGMA_PX)
    if E is None or E.shape != (3, 3):
        return None
    n, R, t, m2 = cv2.recoverPose(E, p0, p1, K, mask=m.copy())
    inl = m2.ravel() > 0
    if inl.sum() < min_pts:
        return None
    H, _ = cv2.findHomography(p0, p1, cv2.RANSAC, 2.0 * SIGMA_PX)
    N = len(p0)
    gE = gric(sampson2(E, p0, p1, Kinv), d=3, k=5, n=N)
    gH = gric(transfer2(H, p0, p1), d=2, k=8, n=N) if H is not None else np.inf
    return R, t.ravel() / np.linalg.norm(t), inl, gE, gH


UNION = "--union" in sys.argv
TAG = next((a.split("=")[1] for a in sys.argv if a.startswith("--tag=")), None)


def main(seqid):
    seq = SeqInput.load(seqid)
    out = seq.root / (f"verified_pairs_{TAG}.npz" if TAG else ("verified_pairs_u.npz" if UNION else "verified_pairs.npz"))
    if out.exists():
        print("exists", out); return
    c = seq.calib
    K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]]); Kinv = np.linalg.inv(K)
    z = np.load(seq.root / (f"tri_matches_{TAG}.npz" if TAG else "tri_matches.npz"))
    zs = np.load(seq.root / "tri_matches_sin.npz") if UNION else None
    N = len(seq.images)
    store, meta = {}, []
    for a in range(N):
        for d in range(1, DMAX + 1):
            if a + d >= N:
                break
            m = z[f"m_{a}_{d}"]
            p0 = z[f"kp_{a}"][m[:, 0]].astype(np.float64); p1 = z[f"kp_{a + d}"][m[:, 1]].astype(np.float64)
            if zs is not None:  # union of raw and SIN-normalised correspondences (index bookkeeping: raw first)
                ms = zs[f"m_{a}_{d}"]
                p0 = np.vstack([p0, zs[f"kp_{a}"][ms[:, 0]].astype(np.float64)])
                p1 = np.vstack([p1, zs[f"kp_{a + d}"][ms[:, 1]].astype(np.float64)])
                m = np.vstack([m, -1 - ms])  # SIN matches stored with negative indices
            if len(p0) < 12:
                continue
            r = pair_model(p0, p1, K, Kinv)
            if r is None:
                continue
            R, t, inl, gE, gH = r
            key = f"{a}_{d}"
            store[f"R_{key}"] = R; store[f"t_{key}"] = t; store[f"i_{key}"] = m[inl].astype(np.int32)
            meta.append((a, d, len(m), int(inl.sum()), gE, gH, float(gE < gH)))
    np.savez_compressed(out, meta=np.array(meta, np.float64).reshape(-1, 7), **store)
    M = np.array(meta).reshape(-1, 7)
    print(seqid, "pairs", len(M), "translation-observable", int(M[:, 6].sum()) if len(M) else 0)


if __name__ == "__main__":
    for s in [a for a in sys.argv[1:] if not a.startswith("--")]:
        main(s)
