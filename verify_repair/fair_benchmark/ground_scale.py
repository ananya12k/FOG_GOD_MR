#!/usr/bin/env python3
"""Ground-plane scale cue across the obscured interval (our module; image-only, no GT).
On a ground robot the camera height above the floor is constant. Before and after V we triangulate verified
matches (frame k vs k+3, tracker poses), fit the floor plane by RANSAC in the camera frame (normal close to the
camera's vertical axis), and read off the camera height in tracker units. The ratio h_pre / h_post is the scale
change the tracker suffered across V. Prints the estimate (and writes it to a json used by the fusion step)."""
import argparse, json
import cv2, numpy as np
from scipy.spatial.transform import Rotation as Rot
from common import RESULTS, SeqInput, read_tum
from verified_repair import unobserved_interval

def heights(q, z, P, Rw, K, frames):
    hs = []
    for k in frames:
        if f"m_{k}_3" not in z or len(z[f"m_{k}_3"]) < 40: continue
        m = z[f"m_{k}_3"]; p0 = z[f"kp_{k}"][m[:, 0]].astype(np.float64); p1 = z[f"kp_{k+3}"][m[:, 1]].astype(np.float64)
        E, mk = cv2.findEssentialMat(p0, p1, K, cv2.RANSAC, 0.999, 1.0)
        if E is None or E.shape != (3, 3): continue
        sel = mk.ravel() > 0; p0, p1 = p0[sel], p1[sel]
        if len(p0) < 30: continue
        def proj(i):
            Rc = Rw[i].T; return K @ np.c_[Rc, -Rc @ P[i]]
        X = cv2.triangulatePoints(proj(k), proj(k + 3), p0.T, p1.T); X = (X[:3] / X[3]).T
        Xc = (Rw[k].T @ (X - P[k]).T).T
        base = np.linalg.norm(P[k + 3] - P[k])
        ok = (Xc[:, 2] > 0) & (Xc[:, 2] < 60 * base) & (Xc[:, 1] > 0)
        Xc = Xc[ok]
        if len(Xc) < 20: continue
        best = None
        rng = np.random.default_rng(k)
        for _ in range(200):
            s3 = Xc[rng.choice(len(Xc), 3, replace=False)]
            n = np.cross(s3[1] - s3[0], s3[2] - s3[0]); nn = np.linalg.norm(n)
            if nn < 1e-12: continue
            n /= nn
            if abs(n[1]) < 0.85: continue
            dd = n @ s3[0]; res = np.abs(Xc @ n - dd)
            thr = 0.02 * np.median(np.abs(Xc @ n))
            inl = res < thr
            if best is None or inl.sum() > best[0]: best = (inl.sum(), abs(dd), inl.sum() / len(Xc))
        if best and best[0] >= 12 and best[2] > 0.25: hs.append(best[1])
    return np.array(hs)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seq"); ap.add_argument("--src"); ap.add_argument("--run", default="run_01")
    ap.add_argument("--cache", default="tri_matches.npz"); a = ap.parse_args()
    q = SeqInput.load(a.seq); t, P, Qt = read_tum(RESULTS / a.seq / a.src / a.run / "trajectory_final.txt"); Rw = Rot.from_quat(Qt).as_matrix()
    c = q.calib; K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])
    z = np.load(q.root / a.cache); g0, g1, _ = unobserved_interval(q); fps = 1 / np.median(np.diff(q.timestamps)); W = int(20 * fps)
    pre = heights(q, z, P, Rw, K, range(max(0, g0 - W), g0 - 5, 2)); post = heights(q, z, P, Rw, K, range(g1 + 5, min(len(P) - 4, g1 + W), 2))
    if len(pre) >= 10 and len(post) >= 10:
        r = np.median(pre) / np.median(post)
        spread = np.std(np.log(pre)) ** 2 / len(pre) + np.std(np.log(post)) ** 2 / len(post)
        print(json.dumps(dict(seq=a.seq, run=a.run, n_pre=len(pre), n_post=len(post), h_pre=float(np.median(pre)), h_post=float(np.median(post)), ratio=float(r), log_sd=float(np.sqrt(spread)))))
    else:
        print(json.dumps(dict(seq=a.seq, run=a.run, n_pre=len(pre), n_post=len(post), ratio=None)))
