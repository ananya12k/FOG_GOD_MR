#!/usr/bin/env python3
"""DIAGNOSIS ONLY (uses GT): compare match caches (e.g. pretrained vs FogGlue matchers) as evidence.
Per cache: (a) coverage = fraction of GT-bad DROID steps (run_01; rot > 2 deg or dir > 20 deg) whose span-1
verified model is accurate (rot < 2, dir < 20 vs GT); (b) baseline-ratio observations: count and median
|log error| vs GT. Usage: diag_caches.py out.csv "cacheA.npz,cacheB.npz,..." seq1 seq2 ...
"""
import sys

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R

from common import RESULTS, SeqInput, read_tum
from verified_scale import observations, rel_pose


def main(out, caches, seqs):
    rows = []
    for s in seqs:
        q = SeqInput.load(s); g = q.gt(); G = g[:, 1:4]; Rg = R.from_quat(g[:, 4:8]).as_matrix()
        c = q.calib; K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])
        t, X, Q = read_tum(RESULTS / s / "droid/run_01/trajectory_final.txt"); Rw = R.from_quat(Q).as_matrix()
        N = min(len(X), len(G))
        bad = []
        for k in range(N - 1):
            Rt = Rg[k + 1].T @ Rg[k]; tg = Rg[k + 1].T @ (G[k] - G[k + 1])
            if np.linalg.norm(tg) < 1e-6:
                continue
            tg = tg / np.linalg.norm(tg)
            Rd = Rw[k + 1].T @ Rw[k]; td = Rw[k + 1].T @ (X[k] - X[k + 1])
            rd = np.degrees(R.from_matrix(Rt.T @ Rd).magnitude())
            dd = np.degrees(np.arccos(np.clip(td @ tg / (np.linalg.norm(td) + 1e-12), -1, 1)))
            if rd > 2 or dd > 20:
                bad.append((k, Rt, tg))
        for cn in caches:
            z = np.load(q.root / cn)
            ok = 0
            for k, Rt, tg in bad:
                key = f"m_{k}_1"
                if key not in z or len(z[key]) < 12:
                    continue
                m = z[key]
                p0 = z[f"kp_{k}"][m[:, 0]].astype(np.float64); p1 = z[f"kp_{k + 1}"][m[:, 1]].astype(np.float64)
                r = rel_pose(p0, p1, K)
                if r is None:
                    continue
                re = np.degrees(R.from_matrix(Rt.T @ r[0]).magnitude())
                de = np.degrees(np.arccos(np.clip(r[1] @ tg / np.linalg.norm(r[1]), -1, 1)))
                ok += bool(re < 2 and de < 20)
            O = observations(z, K, len(q.images))
            err = []
            for i, k, mm, lr in O[:, :4]:
                i, k, mm = int(i), int(k), int(mm)
                if mm >= len(G):
                    continue
                a, b = np.linalg.norm(G[k] - G[i]), np.linalg.norm(G[mm] - G[k])
                if a > 1e-4 and b > 1e-4:
                    err.append(abs(lr - np.log(b / a)))
            err = np.array(err)
            rows.append(dict(seq=s, cache=cn, n_bad=len(bad), cover=ok / max(len(bad), 1), n_obs=len(err),
                             med_err=float(np.median(err)) if len(err) else np.nan,
                             frac_err_lt_0p1=float((err < 0.1).mean()) if len(err) else np.nan))
            print(rows[-1], flush=True)
    D = pd.DataFrame(rows); D.to_csv(out, index=False)
    print(D.groupby("cache")[["cover", "n_obs", "med_err", "frac_err_lt_0p1"]].mean().round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2].split(","), sys.argv[3:])
