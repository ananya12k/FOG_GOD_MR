#!/usr/bin/env python3
"""Verified chaining: keep the SLAM's frame-to-frame motion only where independent two-view geometry
confirms it; replace the contradicted steps (rotation, translation direction, scale) by the two-view estimate.

Per step t -> t+1 (cached SuperPoint+LightGlue matches, essential-matrix RANSAC, intrinsics only):
  * two-view relative rotation R_E and translation direction u_E (scale-free), with inlier count n_E.
  * SLAM relative rotation R_S, direction u_S, length l_S.
Step is CONTRADICTED if n_E >= n_min and (angle(R_S, R_E) > rot_thr or angle(u_S, u_E) > dir_thr).
Contradicted steps take R_E and u_E; their length is set from the neighbouring verified steps via the
two-view triplet depth ratio (scale-free: depth of shared points in camera t triangulated from (t-1,t)
and from (t,t+1) with unit baselines gives |B_t,t+1| / |B_t-1,t|). No GT is used.
"""
import argparse
import json
import shutil

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from common import RESULTS, SeqInput, read_tum


def two_view(z, K, a, d, n_min):
    m = z[f"m_{a}_{d}"] if f"m_{a}_{d}" in z else np.zeros((0, 2), int)
    if len(m) < n_min:
        return None
    p0 = z[f"kp_{a}"][m[:, 0]].astype(np.float64)
    p1 = z[f"kp_{a + d}"][m[:, 1]].astype(np.float64)
    E, mask = cv2.findEssentialMat(p0, p1, K, cv2.RANSAC, 0.999, 1.0)
    if E is None or E.shape != (3, 3):
        return None
    n, Rm, tv, mask2 = cv2.recoverPose(E, p0, p1, K, mask=mask.copy())
    if n < n_min:
        return None
    Rrel = Rot.from_matrix(Rm.T)            # camera a+d -> camera a
    u = (-Rm.T @ tv).ravel(); u /= np.linalg.norm(u) + 1e-12   # centre of a+d in camera a
    inl = mask2.ravel() > 0
    return dict(R=Rrel, u=u, n=int(n), idx=m[inl], P=(np.eye(3, 4), np.hstack([Rm, tv])))


def unit_depths(K, rel, kp_a, kp_b, idx):
    """Depths in camera a of matched points, triangulated with a UNIT baseline (from two_view)."""
    P0, P1 = rel["P"]
    X = cv2.triangulatePoints(K @ P0, K @ P1, kp_a[idx[:, 0]].T.astype(np.float64), kp_b[idx[:, 1]].T.astype(np.float64))
    X = X[:3] / X[3]
    return X[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--src", default="droid")
    ap.add_argument("--run", default="run_01")
    ap.add_argument("--name", default="vchain")
    ap.add_argument("--n-min", type=int, default=30, help="same verifiability threshold as GapSLAM")
    ap.add_argument("--rot-thr", type=float, default=2.0, help="deg")
    ap.add_argument("--dir-thr", type=float, default=15.0, help="deg")
    ap.add_argument("--no-scale", action="store_true")
    a = ap.parse_args()
    seq = SeqInput.load(a.seq)
    src = RESULTS / a.seq / a.src / a.run
    tt, P, q = read_tum(src / "trajectory_final.txt")
    Rs = Rot.from_quat(q)
    N = len(P)
    z = np.load(seq.root / "tri_matches.npz")
    c = seq.calib
    K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])

    Rrel, bvec, flags, tv_cache = [], [], [], {}
    for t in range(N - 1):
        RS = Rs[t].inv() * Rs[t + 1]
        b = Rs[t].inv().apply(P[t + 1] - P[t])      # SLAM step in camera t
        l = np.linalg.norm(b)
        tv = two_view(z, K, t, 1, a.n_min)
        tv_cache[t] = tv
        bad = False
        if tv is not None and l > 1e-12:
            er = np.degrees((RS.inv() * tv["R"]).magnitude())
            ed = np.degrees(np.arccos(np.clip(b @ tv["u"] / l, -1, 1)))
            bad = er > a.rot_thr or ed > a.dir_thr
        if bad:
            Rrel.append(tv["R"]); bvec.append(tv["u"] * l)  # length fixed below
        else:
            Rrel.append(RS); bvec.append(b)
        flags.append(bad)
    flags = np.array(flags)
    L = np.array([np.linalg.norm(b) for b in bvec])
    # scale for contradicted steps: propagate from previous step with the two-view triplet ratio
    if not a.no_scale:
        for t in np.flatnonzero(flags):
            if t == 0:
                continue
            prev, cur = tv_cache.get(t - 1), tv_cache.get(t)
            if prev is None or cur is None:
                continue
            # shared keypoints of frame t: prev idx[:,1] (in t) and cur idx[:,0] (in t)
            common, ia, ib = np.intersect1d(prev["idx"][:, 1], cur["idx"][:, 0], return_indices=True)
            if len(common) < 10:
                continue
            # depth in camera t from (t-1,t): triangulate in camera t-1 then transform; simpler: use cur pair
            zc = unit_depths(K, cur, z[f"kp_{t}"], z[f"kp_{t + 1}"], cur["idx"][ib])       # in cam t, |B_t,t+1| = 1
            zp_cam_prev = cv2.triangulatePoints(K @ prev["P"][0], K @ prev["P"][1],
                                                z[f"kp_{t - 1}"][prev["idx"][ia, 0]].T.astype(np.float64),
                                                z[f"kp_{t}"][prev["idx"][ia, 1]].T.astype(np.float64))
            Xp = (zp_cam_prev[:3] / zp_cam_prev[3]).T                                       # cam t-1, |B|=1
            Rm, tvec = prev["P"][1][:, :3], prev["P"][1][:, 3]
            zp = (Xp @ Rm.T + tvec)[:, 2]                                                   # depth in cam t
            ok = (zc > 0) & (zp > 0)
            if ok.sum() < 10:
                continue
            ratio = float(np.median(zp[ok] / zc[ok]))   # = |B_t,t+1| / |B_t-1,t|
            if np.isfinite(ratio) and 0.05 < ratio < 20:
                L[t] = ratio * L[t - 1]
                bvec[t] = bvec[t] / (np.linalg.norm(bvec[t]) + 1e-12) * L[t]
    # recompose
    Rc, Pc = [Rs[0]], [P[0]]
    for t in range(N - 1):
        Pc.append(Pc[-1] + Rc[-1].apply(bvec[t]))
        Rc.append(Rc[-1] * Rrel[t])
    Pc = np.array(Pc); Qc = Rot.concatenate(Rc).as_quat()
    out = RESULTS / a.seq / a.name / a.run
    shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
    for f in ("frame_stats.csv", "console.log"):
        if (src / f).exists():
            shutil.copy(src / f, out / f)
    with (out / "trajectory_final.txt").open("w") as h:
        for t_, x, qq in zip(tt, Pc, Qc):
            h.write(f"{t_:.6f} {x[0]:.6f} {x[1]:.6f} {x[2]:.6f} {qq[0]:.8f} {qq[1]:.8f} {qq[2]:.8f} {qq[3]:.8f}\n")
    meta = json.loads((src / "run_meta.json").read_text())
    meta.update(method=a.name, base=str(src), contradicted_steps=int(flags.sum()), n_min=a.n_min,
                rot_thr=a.rot_thr, dir_thr=a.dir_thr, scale=not a.no_scale)
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"{a.seq} {a.run}: contradicted {flags.sum()}/{N - 1}")


if __name__ == "__main__":
    main()
