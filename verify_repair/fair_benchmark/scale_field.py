#!/usr/bin/env python3
"""Scale-field correction of a monocular trajectory from image-only baseline-ratio evidence (our module).

The SLAM trajectory's per-step lengths carry a slowly drifting, occasionally jumping log-scale error c_j. Every
verified triplet (i < k < m) of the input video gives an image-only observation of log(|B_km| / |B_ik|)
(verified_scale.py). With c constant within each short span, each observation is LINEAR in c:
    mean(c[k:m]) - mean(c[i:k]) = lr_obs - (log|X_m - X_k| - log|X_k - X_i|).
We solve  min_c  sum_obs w * cauchy(A c - b; s)  +  lam * sum_j huber(c_{j+1} - c_j; delta)  with c_0 = 0
(IRLS, sparse least squares). The prior allows both drift and sparse jumps; no ground truth. Then each step is
rescaled by exp(c_j); rotations are unchanged.
Usage: scale_field.py --seq S --run run_01 --src ffY --name ffYc [--evid decF] [--lam 4]
"""
import argparse
import json
import shutil

import numpy as np
from scipy.sparse import csr_matrix, diags, vstack
from scipy.sparse.linalg import lsqr

from common import RESULTS, SeqInput, read_tum


def solve(X, O, lam=4.0, s=0.1, delta=0.05, iters=15):
    N = len(X); M = N - 1
    rows, cols, vals, b, w0 = [], [], [], [], []
    for r, (i, k, m, lr, npts, mad, par) in enumerate(O):
        i, k, m = int(i), int(k), int(m)
        if m >= N:
            continue
        a = np.linalg.norm(X[k] - X[i]); bb = np.linalg.norm(X[m] - X[k])
        if a < 1e-9 or bb < 1e-9:
            continue
        rr = len(b)
        for j in range(k, m):
            rows.append(rr); cols.append(j); vals.append(1.0 / (m - k))
        for j in range(i, k):
            rows.append(rr); cols.append(j); vals.append(-1.0 / (k - i))
        b.append(lr - (np.log(bb) - np.log(a)))
        w0.append(1.0 / (mad ** 2 / max(npts, 1) + 0.02 ** 2) ** 0.5)
    if len(b) < 10:
        return np.zeros(M), 0
    A = csr_matrix((vals, (rows, cols)), shape=(len(b), M)); b = np.array(b); w0 = np.array(w0); w0 /= np.median(w0)
    Dm = diags([-np.ones(M - 1), np.ones(M - 1)], [0, 1], shape=(M - 1, M)).tocsr()
    c = np.zeros(M)
    for _ in range(iters):
        r = A @ c - b
        wo = w0 / (1 + (r / s) ** 2)                       # Cauchy IRLS weights
        dc = Dm @ c
        wd = lam * np.minimum(1.0, delta / np.maximum(np.abs(dc), 1e-12))   # Huber IRLS weights
        G = vstack([diags(np.sqrt(wo)) @ A, diags(np.sqrt(wd)) @ Dm, csr_matrix(([1e3], ([0], [0])), shape=(1, M))])
        h = np.concatenate([np.sqrt(wo) * b, np.zeros(M - 1), [0.0]])
        c = lsqr(G, h, atol=1e-10, btol=1e-10, iter_lim=5000)[0]
    return c, len(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True); ap.add_argument("--run", default="run_01")
    ap.add_argument("--src", default="ffY"); ap.add_argument("--name", default="ffYc")
    ap.add_argument("--evid", default="decF"); ap.add_argument("--lam", type=float, default=4.0)
    a = ap.parse_args()
    q = SeqInput.load(a.seq)
    src = RESULTS / a.seq / a.src / a.run
    t, X, Q = read_tum(src / "trajectory_final.txt")
    O = np.load(q.root / f"verified_ratios_{a.evid}.npy")
    c, nobs = solve(X, O, lam=a.lam)
    steps = np.diff(X, axis=0) * np.exp(c)[:, None]
    Xn = np.vstack([X[:1], X[:1] + np.cumsum(steps, axis=0)])
    out = RESULTS / a.seq / a.name / a.run; out.mkdir(parents=True, exist_ok=True)
    with open(out / "trajectory_final.txt", "w") as f:
        for ti, x, qq in zip(t, Xn, Q):
            f.write(f"{ti:.6f} {x[0]:.6f} {x[1]:.6f} {x[2]:.6f} {qq[0]:.8f} {qq[1]:.8f} {qq[2]:.8f} {qq[3]:.8f}\n")
    meta = json.loads((src / "run_meta.json").read_text())
    meta.update(method=a.name, base=str(src), scale_field=dict(lam=a.lam, evid=a.evid, n_obs=nobs,
                                                                  c_range=[float(c.min()), float(c.max())]))
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1))
    print(a.seq, a.run, "obs", nobs, "c range", round(float(c.min()), 3), round(float(c.max()), 3))


if __name__ == "__main__":
    main()
