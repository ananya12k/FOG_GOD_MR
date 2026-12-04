#!/usr/bin/env python3
"""SLAM-independent baseline-ratio observations from verified feature geometry.

For a triplet i < k < m with verified matches (i,k) and (k,m) sharing keypoints in frame k:
  * relative poses (R, t_hat) of (i,k) and (k,m) from the essential matrix (E-RANSAC + cheirality),
    i.e. from the images only, NOT from any SLAM output;
  * triangulate the shared points with unit baselines -> depths in camera k: z_ik, z_km
    (units of |B_ik| and |B_km| respectively);
  * the same physical depth gives  |B_km| / |B_ik| = z_ik / z_km   (robust median over points).
The SLAM's scale error between the two baselines is then
  e_ikm = log(|B^slam_km| / |B^slam_ik|) - log(z_ik / z_km).
Output per triplet: (i, k, m, log_ratio_obs, n_pts, mad, parallax_deg_med).
"""
import sys

import cv2
import numpy as np

DMAX = 4


def rel_pose(p0, p1, K):
    """E from verified matches -> (R, t_hat, inlier mask) mapping camera-0 points into camera 1."""
    E, mask = cv2.findEssentialMat(p0, p1, K, cv2.RANSAC, 0.999, 1.0)
    if E is None or E.shape != (3, 3):
        return None
    n, R, t, mask2 = cv2.recoverPose(E, p0, p1, K, mask=mask.copy())
    if n < 10:
        return None
    return R, t.ravel(), mask2.ravel() > 0


def depth_in_first(R, t, p0, p1, K):
    """Triangulate with camera 0 = [I|0], camera 1 = [R|t] (|t| = 1). Return depth in cam 0, parallax deg."""
    X = cv2.triangulatePoints(K @ np.eye(3, 4), K @ np.hstack([R, t[:, None]]), p0.T, p1.T)
    X = (X[:3] / X[3]).T
    X1 = X @ R.T + t
    c1 = -R.T @ t  # centre of cam 1 in cam 0
    r0, r1 = X, X - c1
    cosang = (r0 * r1).sum(1) / (np.linalg.norm(r0, axis=1) * np.linalg.norm(r1, axis=1) + 1e-12)
    par = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    ok = (X[:, 2] > 0) & (X1[:, 2] > 0)
    return X[:, 2], par, ok


def observations(z, K, N, min_pts=12, min_par=1.0):
    poses = {}

    def pose(a, d):
        key = (a, d)
        if key not in poses:
            m = z[f"m_{a}_{d}"]
            poses[key] = None
            if len(m) >= min_pts:
                p0 = z[f"kp_{a}"][m[:, 0]].astype(np.float64)
                p1 = z[f"kp_{a + d}"][m[:, 1]].astype(np.float64)
                r = rel_pose(p0, p1, K)
                if r is not None:
                    poses[key] = (r[0], r[1], m[r[2]])
        return poses[key]

    out = []
    for k in range(1, N - 1):
        for d1 in range(1, DMAX + 1):
            i = k - d1
            if i < 0:
                break
            A = pose(i, d1)  # maps cam i -> cam k
            if A is None:
                continue
            for d2 in range(1, DMAX + 1):
                m = k + d2
                if m >= N:
                    break
                B = pose(k, d2)  # maps cam k -> cam m
                if B is None:
                    continue
                common, ia, ib = np.intersect1d(A[2][:, 1], B[2][:, 0], return_indices=True)
                if len(common) < min_pts:
                    continue
                pk = z[f"kp_{k}"][common].astype(np.float64)
                pi = z[f"kp_{i}"][A[2][ia, 0]].astype(np.float64)
                pm = z[f"kp_{m}"][B[2][ib, 1]].astype(np.float64)
                # depth in k from (i,k): express with k as first camera: cam k -> cam i is R^T, -R^T t
                Rik, tik = A[0], A[1]
                zA, parA, okA = depth_in_first(Rik.T, -Rik.T @ tik, pk, pi, K)
                zB, parB, okB = depth_in_first(B[0], B[1], pk, pm, K)
                ok = okA & okB & (parA > min_par) & (parB > min_par)
                if ok.sum() < min_pts:
                    continue
                lr = np.log(zA[ok]) - np.log(zB[ok])  # = log(|B_km| / |B_ik|)
                med = float(np.median(lr))
                out.append((i, k, m, med, int(ok.sum()), float(1.4826 * np.median(np.abs(lr - med))),
                            float(np.median(np.minimum(parA[ok], parB[ok])))))
    return np.array(out, np.float64).reshape(-1, 7)


if __name__ == "__main__":
    from common import SeqInput
    for s in [a for a in sys.argv[1:] if not a.startswith("--")]:
        seq = SeqInput.load(s)
        c = seq.calib
        K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])
        tag = next((a.split("=")[1] for a in sys.argv if a.startswith("--tag=")), None)
        if tag:
            obs = observations(np.load(seq.root / f"tri_matches_{tag}.npz"), K, len(seq.images))
            np.save(seq.root / f"verified_ratios_{tag}.npy", obs); print(s, tag, len(obs)); continue
        if "--sin-only" in sys.argv:
            obs = observations(np.load(seq.root / "tri_matches_sin.npz"), K, len(seq.images))
            np.save(seq.root / "verified_ratios_sin.npy", obs); print(s, len(obs)); continue
        z = np.load(seq.root / "tri_matches.npz")
        obs = observations(z, K, len(seq.images))
        if "--union" in sys.argv:
            obs = np.vstack([obs, observations(np.load(seq.root / "tri_matches_sin.npz"), K, len(seq.images))])
            np.save(seq.root / "verified_ratios_u.npy", obs)
        else:
            np.save(seq.root / "verified_ratios.npy", obs)
        print(s, len(obs))
