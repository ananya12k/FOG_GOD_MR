#!/usr/bin/env python3
"""Triplet scale continuity: repair short scale breaks in a monocular SLAM trajectory, no revisit needed.

Observation (LVS + SubT): DROID is locally near-exact but its scale jumps where a few frames are
geometrically degraded (fog/smoke). Across a short break the scene stays co-visible, so the jump is
observable from the images: for a triplet i < k < m, the depth of the same scene points in camera k
triangulated from (i,k) and from (k,m) must agree. With the SLAM poses, depth scales with the baseline,
so  rho_ikm = median(z_ik / z_km)  is the SLAM's relative scale error between baselines i->k and k->m.

Model: per-step log-scale correction lam_t (step t -> t+1, translation d_t). Corrected positions
x'_{t+1} = x'_t + exp(lam_t) d_t, rotations unchanged. Constraint per triplet:
    log rho + log(|B'_ik|/|B_ik|) - log(|B'_km|/|B_km|) = 0,  B_ab = x_b - x_a,
linearised  log|B'_ab|/|B_ab| ~ sum_{t in [a,b)} (d_t . B_ab)/|B_ab|^2 * lam_t.
Prior: scale is piecewise constant with sparse jumps -> L1 total variation on lam.
Solved by IRLS (Cauchy data weights, L1 TV weights), re-linearised. No GT is used.
Long unobservable gaps have no triplets -> lam stays flat there (handled by GapSLAM afterwards).
"""
import argparse
import json
import shutil
import sys

import cv2
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial.transform import Rotation as Rot

from common import RESULTS, SeqInput, read_tum

DMAX = 4


def triplet_measurements(seq, P, R, min_pts=10, min_angle_deg=1.0, max_reproj=2.0):
    z = np.load(seq.root / "tri_matches.npz")
    c = seq.calib
    K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])
    Kinv = np.linalg.inv(K)
    N = len(P)
    meas = []  # (i, k, m, log_rho, n_pts, mad)

    def depth_in_k(a, k, pa, pk):
        """Triangulate with SLAM poses; return depth in camera k, triangulation angle and reproj ok mask."""
        Ta = np.eye(4); Ta[:3, :3], Ta[:3, 3] = R[a], P[a]
        Tk = np.eye(4); Tk[:3, :3], Tk[:3, 3] = R[k], P[k]
        T = np.linalg.inv(Ta) @ Tk  # camera k -> camera a
        if np.linalg.norm(T[:3, 3]) < 1e-9:
            return None
        Xh = cv2.triangulatePoints(K @ np.eye(3, 4), K @ T[:3], pk.T, pa.T)
        X = (Xh[:3] / Xh[3]).T  # in camera k
        Xa = X @ T[:3, :3].T + T[:3, 3]
        ok = (X[:, 2] > 0) & (Xa[:, 2] > 0)
        def rep(Xc, p):
            q = Xc @ K.T
            return np.linalg.norm(q[:, :2] / np.maximum(q[:, 2:3], 1e-9) - p, axis=1)
        ok &= (rep(X, pk) < max_reproj) & (rep(Xa, pa) < max_reproj)
        ca = -T[:3, :3].T @ T[:3, 3]  # centre of a in camera k
        r1, r2 = X, X - ca
        cosang = (r1 * r2).sum(1) / (np.linalg.norm(r1, axis=1) * np.linalg.norm(r2, axis=1) + 1e-12)
        ok &= np.degrees(np.arccos(np.clip(cosang, -1, 1))) > min_angle_deg
        return X[:, 2], ok

    for k in range(1, N - 1):
        kpk = z[f"kp_{k}"]
        for d1 in range(1, DMAX + 1):
            i = k - d1
            if i < 0:
                break
            mik = z[f"m_{i}_{d1}"]  # (idx_i, idx_k)
            if len(mik) < min_pts:
                continue
            for d2 in range(1, DMAX + 1):
                m = k + d2
                if m >= N:
                    break
                mkm = z[f"m_{k}_{d2}"]  # (idx_k, idx_m)
                if len(mkm) < min_pts:
                    continue
                common, ia, ib = np.intersect1d(mik[:, 1], mkm[:, 0], return_indices=True)
                if len(common) < min_pts:
                    continue
                pk = kpk[common].astype(np.float64)
                pi = z[f"kp_{i}"][mik[ia, 0]].astype(np.float64)
                pm = z[f"kp_{m}"][mkm[ib, 1]].astype(np.float64)
                r1 = depth_in_k(i, k, pi, pk)
                r2 = depth_in_k(m, k, pm, pk)
                if r1 is None or r2 is None:
                    continue
                ok = r1[1] & r2[1]
                if ok.sum() < min_pts:
                    continue
                lr = np.log(r1[0][ok]) - np.log(r2[0][ok])
                med = float(np.median(lr))
                mad = float(np.median(np.abs(lr - med))) * 1.4826
                meas.append((i, k, m, med, int(ok.sum()), mad))
    return np.array(meas, dtype=np.float64).reshape(-1, 6)


def solve(P, meas, alpha=1.0, sigma=0.1, iters=30, relin=3):
    N = len(P)
    T = N - 1
    D = np.diff(P, axis=0)
    lam = np.zeros(T)
    G = sp.diags([-np.ones(T - 1), np.ones(T - 1)], [0, 1], shape=(T - 1, T))
    for _ in range(relin):
        # corrected step vectors at current lam
        Dc = D * np.exp(lam)[:, None]
        Xc = np.vstack([np.zeros(3), np.cumsum(Dc, axis=0)])
        rows, cols, vals, b, wmeas = [], [], [], [], []
        for r, (i, k, m, lr, n, mad) in enumerate(meas):
            i, k, m = int(i), int(k), int(m)
            Bik, Bkm = Xc[k] - Xc[i], Xc[m] - Xc[k]
            nik, nkm = Bik @ Bik, Bkm @ Bkm
            if nik < 1e-18 or nkm < 1e-18:
                b.append(0.0); wmeas.append(0.0); continue
            a1 = Dc[i:k] @ Bik / nik
            a2 = Dc[k:m] @ Bkm / nkm
            rows += [r] * (k - i + m - k); cols += list(range(i, k)) + list(range(k, m))
            vals += list(a1) + list(-a2)
            # residual at current lam: lr + log|Bik(lam)|/|Bik(0)| - log|Bkm(lam)|/|Bkm(0)|
            B0ik, B0km = P[k] - P[i], P[m] - P[k]
            cur = lr + 0.5 * np.log(nik / max(B0ik @ B0ik, 1e-18)) - 0.5 * np.log(nkm / max(B0km @ B0km, 1e-18))
            # linear model: cur + A (lam_new - lam) = 0  ->  A lam_new = A lam - cur
            b.append(-cur); wmeas.append(min(np.sqrt(n), 10.0))
        A = sp.csr_matrix((vals, (rows, cols)), shape=(len(meas), T))
        b = np.asarray(b) + A @ lam
        wmeas = np.asarray(wmeas)
        x = lam.copy()
        for _ in range(iters):
            res = A @ x - b
            wd = wmeas / (1.0 + (res / sigma) ** 2)  # Cauchy IRLS
            g = G @ x
            wt = alpha / np.maximum(np.abs(g), 1e-3)  # L1 TV IRLS
            H = A.T @ sp.diags(wd / sigma ** 2) @ A + G.T @ sp.diags(wt) @ G + 1e-6 * sp.eye(T)
            rhs = A.T @ (wd / sigma ** 2 * b)
            x_new = spla.spsolve(H.tocsc(), rhs)
            x_new -= np.median(x_new)  # gauge: global scale is irrelevant (Sim3)
            if np.max(np.abs(x_new - x)) < 1e-5:
                x = x_new; break
            x = x_new
        lam = x
    return lam


def _design(P, meas, lam):
    """Linearised system A lam_new ~ b at current lam (see solve)."""
    T = len(P) - 1
    D = np.diff(P, axis=0)
    Dc = D * np.exp(lam)[:, None]
    Xc = np.vstack([np.zeros(3), np.cumsum(Dc, axis=0)])
    rows, cols, vals, b, w = [], [], [], [], []
    for r, (i, k, m, lr, n, mad) in enumerate(meas):
        i, k, m = int(i), int(k), int(m)
        Bik, Bkm = Xc[k] - Xc[i], Xc[m] - Xc[k]
        nik, nkm = Bik @ Bik, Bkm @ Bkm
        B0ik, B0km = P[k] - P[i], P[m] - P[k]
        if min(nik, nkm, B0ik @ B0ik, B0km @ B0km) < 1e-18:
            b.append(0.0); w.append(0.0); continue
        rows += [r] * (m - i); cols += list(range(i, m))
        vals += list(Dc[i:k] @ Bik / nik) + list(-(Dc[k:m] @ Bkm / nkm))
        cur = lr + 0.5 * np.log(nik / (B0ik @ B0ik)) - 0.5 * np.log(nkm / (B0km @ B0km))
        b.append(-cur); w.append(1.0)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(len(meas), T))
    return A, np.asarray(b) + A @ lam, np.asarray(w)


def cauchy_cost(r, sigma):
    return 0.5 * sigma ** 2 * np.log1p((r / sigma) ** 2)


def fit_segments(P, meas, breaks, sigma, relin=3, iters=30):
    """lam piecewise constant with jumps exactly at `breaks` (step indices). Returns lam, robust cost."""
    T = len(P) - 1
    seg = np.zeros(T, int)
    for bk in sorted(breaks):
        seg[bk:] += 1
    S = sp.csr_matrix((np.ones(T), (np.arange(T), seg)), shape=(T, seg.max() + 1))
    lam = np.zeros(T)
    for _ in range(relin):
        A, b, w = _design(P, meas, lam)
        AS = A @ S
        mu = np.zeros(S.shape[1])
        for _ in range(iters):
            r = AS @ mu - b
            wd = w / (1 + (r / sigma) ** 2)
            H = (AS.T @ sp.diags(wd) @ AS).toarray() + 1e-9 * np.eye(len(mu))
            H[0, :] = 0; H[0, 0] = 1  # gauge: first segment fixed (global scale is irrelevant)
            g = AS.T @ (wd * b); g[0] = 0
            mu_new = np.linalg.solve(H, g)
            if np.max(np.abs(mu_new - mu)) < 1e-6:
                mu = mu_new; break
            mu = mu_new
        lam = S @ mu
    A, b, w = _design(P, meas, lam)
    cost = float((w * cauchy_cost(A @ lam - b, sigma)).sum())
    return lam, cost


def select_breaks(P, meas, sigma=0.1, alpha=1.0, cand_thr=0.05, kappa=1.0, max_cand=40):
    """Stage 1: TV-L1 proposes candidate break steps. Stage 2: piecewise-constant refit + backward
    elimination: a break survives only if removing it raises the robust cost by > kappa*sigma^2*log(n)."""
    lam_tv = solve(P, meas, alpha=alpha, sigma=sigma)
    g = np.abs(np.diff(lam_tv))
    cand = []
    for t in np.argsort(-g):
        if g[t] < cand_thr or len(cand) >= max_cand:
            break
        if all(abs(t + 1 - c) > DMAX for c in cand):  # one candidate per break region
            cand.append(int(t + 1))
    pen = kappa * sigma ** 2 * np.log(max(len(meas), 2))
    breaks = sorted(cand)
    lam, cost = fit_segments(P, meas, breaks, sigma)
    while breaks:
        trials = [(fit_segments(P, meas, [b for b in breaks if b != x], sigma), x) for x in breaks]
        (lam_b, cost_b), x = min(trials, key=lambda z: z[0][1])
        if cost_b - cost > pen:
            break
        breaks.remove(x); lam, cost = lam_b, cost_b
    return lam, breaks, lam_tv

def exact_residual(P, meas, lam):
    """r_j = log rho + log|B'_ik|/|B_ik| - log|B'_km|/|B_km| for every triplet, at log-scale field lam."""
    D = np.diff(P, axis=0) * np.exp(lam)[:, None]
    Xc = np.vstack([np.zeros(3), np.cumsum(D, axis=0)])
    X0 = np.vstack([np.zeros(3), np.cumsum(np.diff(P, axis=0), axis=0)])
    i, k, m = meas[:, 0].astype(int), meas[:, 1].astype(int), meas[:, 2].astype(int)
    n = lambda X, a, b: np.linalg.norm(X[b] - X[a], axis=1) + 1e-12
    return meas[:, 3] + np.log(n(Xc, i, k) / n(X0, i, k)) - np.log(n(Xc, k, m) / n(X0, k, m))


def lam_from_jumps(T, jumps, sizes):
    lam = np.zeros(T)
    for t, d in zip(jumps, sizes):
        lam[t:] += d
    return lam


def solve_jumps(P, meas, min_jump=0.15, z_min=5.0, max_jumps=20):
    """Greedy change-point detection on the log-scale field (piecewise constant, sparse jumps).

    A jump at step t multiplies all later steps by exp(delta). Candidate gains are computed with the
    linearised model; accepted jumps are refit jointly with the exact residual (Cauchy loss).
    Gate: |delta| >= min_jump AND the robust z-score of delta >= z_min (triplets near t only)."""
    from scipy.optimize import least_squares
    T = len(P) - 1
    jumps, sizes = [], []
    w = np.minimum(np.sqrt(meas[:, 4]), 10.0)
    for _ in range(max_jumps):
        lam = lam_from_jumps(T, jumps, sizes)
        r = exact_residual(P, meas, lam)
        sig = 1.4826 * np.median(np.abs(r)) + 1e-3
        best = None
        for t in range(1, T):
            if t in jumps:
                continue
            e = np.zeros(T); e[t:] = 1e-3
            f = (exact_residual(P, meas, lam + e) - r) / 1e-3  # d r / d delta (local)
            sel = np.abs(f) > 1e-3
            if sel.sum() < 5:
                continue
            fs, rs, ws = f[sel], r[sel], w[sel]
            # robust 1-D fit of delta: weighted median of -rs/fs
            cand = -rs / fs; wt = ws * fs ** 2
            o = np.argsort(cand); c = np.cumsum(wt[o]); d = cand[o][np.searchsorted(c, c[-1] / 2)]
            res = rs + d * fs
            gain = np.sum(ws * np.log1p((rs / sig) ** 2)) - np.sum(ws * np.log1p((res / sig) ** 2))
            se = 1.4826 * np.median(np.abs(cand - d)) / np.sqrt(sel.sum()) + 1e-6
            if abs(d) >= min_jump and abs(d) / se >= z_min and (best is None or gain > best[0]):
                best = (gain, t, d)
        if best is None:
            break
        jumps.append(best[1]); sizes.append(best[2])
        fun = lambda s: np.sqrt(w) * exact_residual(P, meas, lam_from_jumps(T, jumps, s))
        sizes = list(least_squares(fun, np.array(sizes), loss="cauchy", f_scale=sig).x)
        keep = [abs(x) >= min_jump for x in sizes]
        jumps = [j for j, kk in zip(jumps, keep) if kk]; sizes = [x for x, kk in zip(sizes, keep) if kk]
    return lam_from_jumps(T, jumps, sizes), jumps, sizes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--src", default="droid")
    ap.add_argument("--run", default="run_01")
    ap.add_argument("--name", default="sc")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--sigma", type=float, default=0.1)
    ap.add_argument("--mode", default="select", choices=["select", "jumps", "tv"])
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--min-jump", type=float, default=0.15)
    ap.add_argument("--z-min", type=float, default=5.0)
    a = ap.parse_args()
    seq = SeqInput.load(a.seq)
    src = RESULTS / a.seq / a.src / a.run
    tt, P, q = read_tum(src / "trajectory_final.txt")
    assert len(tt) == len(seq.timestamps), "expects a pose for every manifest frame (DROID fills all)"
    Rw = Rot.from_quat(q).as_matrix()
    cache = RESULTS / a.seq / a.src / a.run / "triplets.npy"
    if cache.exists():
        meas = np.load(cache)
    else:
        meas = triplet_measurements(seq, P, Rw); np.save(cache, meas)
    breaks = []
    if len(meas) == 0:
        lam = np.zeros(len(P) - 1)
    elif a.mode == "tv":
        lam = solve(P, meas, alpha=a.alpha, sigma=a.sigma)
    elif a.mode == "jumps":
        lam, J, S = solve_jumps(P, meas, a.min_jump, a.z_min); breaks = [int(j) for j in J]
    else:
        lam, breaks, _ = select_breaks(P, meas, sigma=a.sigma, alpha=a.alpha, kappa=a.kappa)
    D = np.diff(P, axis=0) * np.exp(lam)[:, None]
    Pc = np.vstack([P[:1], P[0] + np.cumsum(D, axis=0)])
    out = RESULTS / a.seq / a.name / a.run
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for f in ("frame_stats.csv", "console.log"):
        if (src / f).exists():
            shutil.copy(src / f, out / f)
    with (out / "trajectory_final.txt").open("w") as h:
        for t, x, qq in zip(tt, Pc, q):
            h.write(f"{t:.6f} {x[0]:.6f} {x[1]:.6f} {x[2]:.6f} {qq[0]:.8f} {qq[1]:.8f} {qq[2]:.8f} {qq[3]:.8f}\n")
    jumps = np.flatnonzero(np.abs(np.diff(lam)) > 0.05)
    meta = json.loads((src / "run_meta.json").read_text())
    meta.update(method=a.name, base=str(src), triplets=int(len(meas)), alpha=a.alpha, sigma=a.sigma,
                kappa=a.kappa, mode=a.mode, breaks=[int(x) for x in breaks],
                lam_range=[float(lam.min()), float(lam.max())], n_jumps=int(len(jumps)),
                min_jump=a.min_jump, z_min=a.z_min)
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2))
    np.save(out / "lam.npy", lam)
    print(f"{a.seq} {a.run}: triplets {len(meas)}  lam [{lam.min():.2f},{lam.max():.2f}]  breaks {breaks}")


if __name__ == "__main__":
    main()
