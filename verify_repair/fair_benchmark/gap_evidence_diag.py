#!/usr/bin/env python3
"""Diagnostic (GT only to measure): verified two-view evidence (frame k vs k+3) inside the smoke gap per detector."""
import sys, json
import cv2, numpy as np
from scipy.spatial.transform import Rotation as Rot
from common import SeqInput
from evaluate import key
seq = sys.argv[1]; q = SeqInput.load(seq); c = q.calib
K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])
g0, g1 = json.load(open(f"results/{seq}/ffY_gs/run_01/run_meta.json"))["gap_blend"]
gt = q.gt(); GR = dict(zip(key(gt[:, 0]), Rot.from_quat(gt[:, 4:8]).as_matrix())); ks = key(q.timestamps)
for c_ in ["tri_matches.npz", "tri_matches_aliked.npz", f"tri_matches_aliked_ff_all.npz"]:
    z = np.load(f"inputs/{seq}/{c_}"); n_in, rerr = [], []
    for k in range(g0, g1 + 1):
        if f"m_{k}_3" not in z: n_in.append(0); continue
        m = z[f"m_{k}_3"]
        if len(m) < 8: n_in.append(0); continue
        p0 = z[f"kp_{k}"][m[:, 0]].astype(np.float64); p1 = z[f"kp_{k+3}"][m[:, 1]].astype(np.float64)
        E, mk = cv2.findEssentialMat(p0, p1, K, cv2.RANSAC, 0.999, 1.0)
        if E is None or E.shape != (3, 3): n_in.append(0); continue
        n, R, t, mk2 = cv2.recoverPose(E, p0, p1, K, mask=mk.copy()); n_in.append(int(mk2.sum()))
        if mk2.sum() >= 15 and ks[k] in GR and ks[k + 3] in GR:
            Rg = (GR[ks[k + 3]].T @ GR[ks[k]])
            rerr.append(np.degrees(Rot.from_matrix(R.T @ Rg).magnitude()))
    n_in = np.array(n_in)
    print(f"{seq} {c_:32s} gap {g0}-{g1}: frames >=30 inl {np.mean(n_in>=30):.2f}, >=15 inl {np.mean(n_in>=15):.2f}, median inl {np.median(n_in):.0f}; rot err (>=15 inl) med {np.median(rerr) if rerr else float('nan'):.2f} deg n={len(rerr)}")
