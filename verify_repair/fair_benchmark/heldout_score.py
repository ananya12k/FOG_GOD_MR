#!/usr/bin/env python3
"""Held-out consistency of a trajectory with SIN-match evidence (never used by the repair decisions):
mean over pairs (a, a+d), d=1..4, of the median Sampson error (px, capped at 20) of SIN matches under the
trajectory's relative pose, and robust mean |log baseline-ratio residual| over SIN triplets. Lower = better."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from common import read_tum
from verified_repair import _sampson


def score(seq, traj_path):
    t, X, q = read_tum(traj_path); Rw = Rot.from_quat(q).as_matrix(); N = len(X)
    c = seq.calib
    Kinv = np.linalg.inv(np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]]))
    z = np.load(seq.root / "tri_matches_sin.npz")
    e = []
    for a in range(N):
        for d in range(1, 5):
            b = a + d
            if b >= N:
                break
            m = z[f"m_{a}_{d}"]
            if len(m) < 8:
                continue
            Rab = Rw[b].T @ Rw[a]; tab = Rw[b].T @ (X[a] - X[b])
            e.append(min(_sampson(Rab, tab, z[f"kp_{a}"][m[:, 0]].astype(float), z[f"kp_{b}"][m[:, 1]].astype(float), Kinv), 20.0))
    O = np.load(seq.root / "verified_ratios_sin.npy")
    i, k, m_ = O[:, 0].astype(int), O[:, 1].astype(int), O[:, 2].astype(int)
    n = lambda P, a, b: np.linalg.norm(P[b] - P[a], axis=1) + 1e-12
    r = np.abs(O[:, 3] - np.log(n(X, k, m_) / n(X, i, k)))
    return float(np.mean(e)), float(np.mean(np.minimum(r, 1.0)))
