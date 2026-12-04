#!/usr/bin/env python3
"""Verification-gated pose repair (VGR) of a dense monocular SLAM trajectory.

Finding: DROID's per-step relative pose is far more precise than two-view geometry on almost every step
(rotation ~0.05 deg vs ~0.4 deg), but on a few steps under fog/smoke/fast turns it fails catastrophically
(translation direction off by 70-140 deg) while verified feature geometry (SuperPoint+LightGlue,
E-RANSAC + cheirality) stays within a few degrees.

Method (no GT):
 1. For every step k->k+1 with a verified two-view model: disagreement of DROID vs verified geometry
    in rotation and translation direction.
 2. Gate: a step is contradicted if dir_dis > tau_dir or rot_dis > tau_rot (thresholds are multiples of
    the verified model's own error level, set on the dev split).
 3. Contradicted steps take the verified rotation and translation direction; their length is the local
    median DROID step length (scale is then fixed in step 4). All other steps keep DROID's relative pose.
 4. Scale breaks are removed with SLAM-independent baseline-ratio observations (scale_repair.py).
"""
import argparse
import json
import shutil

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from common import RESULTS, SeqInput, read_tum
from scale_repair import repair as scale_repair
from verified_scale import rel_pose


def verified_steps(seq, min_pts=12, tag=""):
    c = seq.calib
    K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])
    z = np.load(seq.root / (f"tri_matches_{tag}.npz" if tag else "tri_matches.npz"))
    N = len(seq.images)
    out = [None] * (N - 1)
    for k in range(N - 1):
        m = z[f"m_{k}_1"]
        if len(m) < min_pts:
            continue
        r = rel_pose(z[f"kp_{k}"][m[:, 0]].astype(np.float64), z[f"kp_{k + 1}"][m[:, 1]].astype(np.float64), K)
        if r is not None:
            out[k] = (r[0], r[1] / np.linalg.norm(r[1]), int(r[2].sum()))
    return out


def _skew(t):
    return np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])


def _compose(steps, a, b):
    """Relative pose cam a -> cam b from per-step (Rrel, dir, L) (X_{j+1} = R X_j + L*dir)."""
    R, t = np.eye(3), np.zeros(3)
    for j in range(a, b):
        Rj, dj, Lj = steps[j]
        R, t = Rj @ R, Rj @ t + Lj * dj
    return R, t


def _sampson(R, t, p0, p1, Kinv):
    if np.linalg.norm(t) < 1e-12:
        return np.inf
    F = Kinv.T @ _skew(t / np.linalg.norm(t)) @ R @ Kinv
    x0 = np.c_[p0, np.ones(len(p0))]; x1 = np.c_[p1, np.ones(len(p1))]
    Fx0 = x0 @ F.T; Ftx1 = x1 @ F
    num = (x1 * Fx0).sum(1) ** 2
    den = Fx0[:, 0] ** 2 + Fx0[:, 1] ** 2 + Ftx1[:, 0] ** 2 + Ftx1[:, 1] ** 2 + 1e-12
    return float(np.median(np.sqrt(num / den)))


def crossing_consistency(steps, k, z, Kinv, N, dmax=4, min_pts=12):
    """Median Sampson error (px) of verified matches over pairs (a,b) with a<=k<b, b-a>=2."""
    errs = []
    for a in range(max(0, k - dmax + 1), k + 1):
        for b in range(max(k + 1, a + 2), min(N, a + dmax + 1)):
            m = z[f"m_{a}_{b - a}"]
            if len(m) < min_pts:
                continue
            R, t = _compose(steps, a, b)
            errs.append(_sampson(R, t, z[f"kp_{a}"][m[:, 0]].astype(np.float64), z[f"kp_{b}"][m[:, 1]].astype(np.float64), Kinv))
    return float(np.median(errs)) if errs else np.nan, len(errs)


def gate_and_chain(P, Rw, ver, tau_dir=30.0, tau_rot=3.0, win=5, z=None, Kinv=None, ratio=0.5, min_err=1.0, post=None):
    """Returns repaired positions, rotations (cam-to-world) and the substituted-step mask.

    A step is a candidate if DROID and the verified two-view model disagree (dir > tau_dir or rot > tau_rot).
    The substitution is accepted only if independent multi-span evidence (matches over pairs crossing the
    step, span >= 2) is clearly more consistent with it: err_sub < ratio * err_droid and err_droid > min_err px.
    """
    N = len(P)
    steps = []
    cand = np.zeros(N - 1, bool)
    flag = np.zeros(N - 1, bool)
    L = np.linalg.norm(np.diff(P, axis=0), axis=1)
    for k in range(N - 1):
        Rrel = Rw[k + 1].T @ Rw[k]                       # cam k -> cam k+1
        t = Rw[k + 1].T @ (P[k] - P[k + 1])               # centre of k in cam k+1 (recoverPose convention)
        Lk = np.linalg.norm(t)
        steps.append([Rrel, t / max(Lk, 1e-12), Lk])
        v = ver[k]
        if v is None or Lk < 1e-9:
            continue
        rot_dis = np.degrees(Rot.from_matrix(Rrel.T @ v[0]).magnitude())
        dir_dis = np.degrees(np.arccos(np.clip(steps[k][1] @ v[1], -1, 1)))
        if dir_dis > tau_dir or rot_dis > tau_rot or (post is not None and post.get(k, 0.0) > 0.5):
            cand[k] = True
    def substitute(k):
        lo, hi = max(0, k - win), min(N - 1, k + win + 1)
        ok = [j for j in range(lo, hi) if not cand[j]]
        Lrep = float(np.median(L[ok])) if ok else float(np.median(L))
        return [ver[k][0], ver[k][1], Lrep]

    if z is None:  # ablation: accept every two-view contradiction
        for k in np.flatnonzero(cand):
            flag[k] = True; steps[k] = substitute(k)
    else:
        # greedy: accept the most convincing substitution, re-test the rest against the updated chain
        todo = set(np.flatnonzero(cand).tolist())
        while todo:
            best = None
            for k in todo:
                e_c, n_c = crossing_consistency(steps, k, z, Kinv, N)
                if not n_c or not np.isfinite(e_c) or e_c <= min_err:
                    continue
                trial = list(steps); trial[k] = substitute(k)
                e_s, _ = crossing_consistency(trial, k, z, Kinv, N)
                strong = e_s < ratio * e_c                                   # crossing evidence alone
                backed = post is not None and post.get(k, 0.0) > 0.5 and e_s <= e_c  # posterior, not vetoed
                if (strong or backed) and (best is None or e_s / e_c < best[0]):
                    best = (e_s / e_c, k)
            if best is None:
                break
            k = best[1]; steps[k] = substitute(k); flag[k] = True; todo.discard(k)
        # blocks: consecutive contradicted steps (gaps <= 1) that no single substitution could fix
        rest = sorted(todo)
        runs, cur = [], []
        for k in rest:
            if cur and k - cur[-1] > 2:
                runs.append(cur); cur = []
            cur.append(k)
        if cur:
            runs.append(cur)
        for run in runs:
            if len(run) < 2:
                continue
            span = range(run[0], run[-1] + 1)
            trial = list(steps)
            for k in run:
                trial[k] = substitute(k)
            ec = [crossing_consistency(steps, k, z, Kinv, N)[0] for k in span]
            es = [crossing_consistency(trial, k, z, Kinv, N)[0] for k in span]
            ec, es = np.nanmedian(ec) if np.isfinite(ec).any() else np.nan, np.nanmedian(es) if np.isfinite(es).any() else np.nan
            if np.isfinite(ec) and ec > min_err and es < ratio * ec:
                for k in run:
                    steps[k] = trial[k]; flag[k] = True
    Rn, Pn = [Rw[0]], [P[0]]
    for Rrel, d, Lk in steps:
        R1 = Rn[-1] @ Rrel.T
        Pn.append(Pn[-1] - R1 @ (d * Lk))
        Rn.append(R1)
    return np.array(Pn), np.array(Rn), flag


def gate_dp(P, Rw, ver, z, Kinv, win=5, cap=10.0, eps=1e-3, dmin=2, dmax=4, min_pts=12):
    """Exact MAP choice of the pose source of every step (0 = SLAM, 1 = verified two-view model).

    Objective: sum over all verified match pairs (a, b), dmin <= b - a <= dmax, of the robust (capped) median
    Sampson error of their matches under the relative pose composed from the chosen per-step poses.
    Span-1 pairs are excluded: they produced the substitutes, so they would always favour them.
    A verified step uses its rotation and direction with the local median SLAM step length. Ties go to the
    SLAM (eps per substitution). Chain structure -> exact dynamic programming over the last 3 choices.
    """
    N = len(P); T = N - 1
    L = np.linalg.norm(np.diff(P, axis=0), axis=1)
    sD, sV = [], []
    for k in range(T):
        Rrel = Rw[k + 1].T @ Rw[k]; t = Rw[k + 1].T @ (P[k] - P[k + 1]); Lk = np.linalg.norm(t)
        sD.append([Rrel, t / max(Lk, 1e-12), Lk])
        if ver[k] is not None and Lk > 1e-9:
            Lrep = float(np.median(L[max(0, k - win):k + win + 1]))
            sV.append([ver[k][0], ver[k][1], Lrep])
        else:
            sV.append(None)
    avail = np.array([v is not None for v in sV])
    # pair cost tables over the choices of the steps they span
    tables = {}
    for a in range(T):
        for d in range(dmin, dmax + 1):
            b = a + d
            if b > T or f"m_{a}_{d}" not in z:
                continue
            m = z[f"m_{a}_{d}"]
            if len(m) < min_pts:
                continue
            p0 = z[f"kp_{a}"][m[:, 0]].astype(np.float64); p1 = z[f"kp_{b}"][m[:, 1]].astype(np.float64)
            if not avail[a:b].any():
                continue
            tab = np.full(2 ** d, np.inf)
            for combo in range(2 ** d):
                bits = [(combo >> (d - 1 - j)) & 1 for j in range(d)]       # bits[j] = choice of step a+j
                if any(bt and not avail[a + j] for j, bt in enumerate(bits)):
                    continue
                st = [sV[a + j] if bt else sD[a + j] for j, bt in enumerate(bits)]
                Rc, tc = np.eye(3), np.zeros(3)
                for Rj, dj, Lj in st:
                    Rc, tc = Rj @ Rc, Rj @ tc + Lj * dj
                tab[combo] = min(_sampson(Rc, tc, p0, p1, Kinv), cap)
            tables.setdefault(b - 1, []).append((a, d, tab))
    # DP: state at step k = (c_{k-2}, c_{k-1}, c_k) as 3 bits
    INF = 1e18
    V = np.full((T, 8), INF); back = np.zeros((T, 8), int)
    for k in range(T):
        for s in range(8):
            ck = s & 1
            if ck and not avail[k]:
                continue
            prevs = range(8) if k > 0 else [0]
            best, arg = INF, 0
            for sp in prevs:
                if k > 0 and ((sp & 3) != (s >> 1)):
                    continue
                base = V[k - 1][sp] if k > 0 else 0.0
                if base >= INF:
                    continue
                ctx = ((sp >> 2) & 1, (s >> 2) & 1, (s >> 1) & 1, ck)   # c_{k-3}, c_{k-2}, c_{k-1}, c_k
                cost = 0.0
                for a, d, tab in tables.get(k, []):
                    bits = ctx[4 - d:]
                    idx = 0
                    for bt in bits:
                        idx = (idx << 1) | bt
                    cost += tab[idx] if np.isfinite(tab[idx]) else cap
                tot = base + cost + eps * ck
                if tot < best:
                    best, arg = tot, sp
            V[k][s], back[k][s] = best, arg
    s = int(np.argmin(V[T - 1])); choice = np.zeros(T, int)
    for k in range(T - 1, -1, -1):
        choice[k] = s & 1
        s = back[k][s]
    steps = [sV[k] if choice[k] else sD[k] for k in range(T)]
    Rn, Pn = [Rw[0]], [P[0]]
    for Rrel, dd, Lk in steps:
        R1 = Rn[-1] @ Rrel.T; Pn.append(Pn[-1] - R1 @ (dd * Lk)); Rn.append(R1)
    return np.array(Pn), np.array(Rn), choice.astype(bool)


def relength(P, Rw, flag, O, win=5):
    """Lengths of substituted steps from verified baseline ratios, chained left to right through runs of
    substitutions: L_k = L_{k-1} * exp(median o_{k-1,k,k+1}); fall back to L_{k+1} * exp(-o_{k,k+1,k+2}) for a
    run start with a non-substituted right neighbour, else the local median of non-substituted steps.
    Non-substituted steps keep their length, so the rest of the trajectory is never rescaled."""
    N = len(P); T = N - 1
    ratio = {}
    for i, k, m, o in O[:, :4]:
        if k - i == 1 and m - k == 1:
            ratio.setdefault(int(k), []).append(o)
    st = []
    for k in range(T):
        t = Rw[k + 1].T @ (P[k] - P[k + 1]); Lk = np.linalg.norm(t)
        st.append([Rw[k + 1].T @ Rw[k], t / max(Lk, 1e-12), Lk])
    L = np.array([x[2] for x in st]); L2 = L.copy()
    for k in np.flatnonzero(flag):
        if k >= 1 and k in ratio:
            L2[k] = L2[k - 1] * np.exp(np.median(ratio[k]))
        elif k + 1 < T and not flag[k + 1] and (k + 1) in ratio:
            L2[k] = L[k + 1] * np.exp(-np.median(ratio[k + 1]))
        else:
            nb = [L[j] for j in range(max(0, k - win), min(T, k + win + 1)) if not flag[j]]
            L2[k] = float(np.median(nb)) if nb else L[k]
    Rn, Pn = [Rw[0]], [P[0]]
    for (Rr, d, _), Lk in zip(st, L2):
        R1 = Rn[-1] @ Rr.T; Pn.append(Pn[-1] - R1 @ (d * Lk)); Rn.append(R1)
    return np.array(Pn), np.array(Rn)


def unobserved_interval(seq, min_inliers=30, merge_s=2.0, min_s=2.0):
    """GapSLAM's unobserved interval V (gap_reanchor.py, same definition): longest run of frames whose
    two-view geometry (k vs k+3) cannot be verified, runs merged within merge_s; None if shorter than min_s.
    Returns (g0, g1, margin_frames)."""
    ver = np.load(seq.root / "verifiability.npy")
    low = ver < min_inliers
    fps = 1.0 / np.median(np.diff(seq.timestamps))
    gapk = int(round(merge_s * fps))
    idxs = np.flatnonzero(low)
    for p_, q_ in zip(idxs[:-1], idxs[1:]):
        if 1 < q_ - p_ <= gapk:
            low[p_:q_] = True
    runs, s_ = [], None
    for k, v in enumerate(np.r_[low, False]):
        if v and s_ is None:
            s_ = k
        if not v and s_ is not None:
            runs.append((s_, k - 1)); s_ = None
    if not runs:
        return None
    g0, g1 = max(runs, key=lambda r: r[1] - r[0])
    if (seq.timestamps[g1] - seq.timestamps[g0]) < min_s:
        return None
    return g0, g1, gapk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--src", default="droid")
    ap.add_argument("--run", default="run_01")
    ap.add_argument("--name", default="vgr")
    ap.add_argument("--tau-dir", type=float, default=30.0)
    ap.add_argument("--tau-rot", type=float, default=3.0)
    ap.add_argument("--no-scale", action="store_true", help="ablation: pose gate only")
    ap.add_argument("--no-gate", action="store_true", help="ablation: scale repair only")
    ap.add_argument("--beta", type=float, default=10.0)
    ap.add_argument("--ratio", type=float, default=0.5, help="accept substitution if crossing error drops below ratio*DROID's")
    ap.add_argument("--min-err", type=float, default=1.0, help="px; DROID's crossing error must exceed this")
    ap.add_argument("--order", default="gs", choices=["gs", "sgs"], help="gate->scale or scale->gate->scale")
    ap.add_argument("--gapfill", action="store_true", help="SIN-match triplets decide scale only where no raw triplet exists")
    ap.add_argument("--validate", action="store_true", help="held-out validation of every repair on SIN-match evidence")
    ap.add_argument("--exclude-post", action="store_true", help="also leave GapSLAM's re-anchored post-gap segment untouched")
    ap.add_argument("--exclude-gap", action="store_true", help="no verified repair inside GapSLAM's unobserved interval")
    ap.add_argument("--spikes", action="store_true", help="scale model: sparse jumps + sparse single-step impulsive outliers")
    ap.add_argument("--len", default="median", choices=["median", "ratio"], help="length of substituted steps")
    ap.add_argument("--evid", default="", help="decision evidence tag ('' = raw SuperPoint cache)")
    ap.add_argument("--val", default="sin", help="held-out validation evidence tag")
    ap.add_argument("--gate", default="greedy", choices=["greedy", "dp"], help="dp: exact MAP per-step source selection")
    ap.add_argument("--hybrid", action="store_true", help="also accept EM-posterior-backed substitutions not vetoed by crossing evidence")
    ap.add_argument("--no-crosscheck", action="store_true", help="ablation: accept every two-view contradiction")
    a = ap.parse_args()
    seq = SeqInput.load(a.seq)
    src = RESULTS / a.seq / a.src / a.run
    tt, P, q = read_tum(src / "trajectory_final.txt")
    assert len(tt) == len(seq.timestamps)
    Rw = Rot.from_quat(q).as_matrix()
    flag = np.zeros(len(P) - 1, bool)
    J, S = [], []
    first_pass = []
    ZN = f"tri_matches_{a.evid}.npz" if a.evid else "tri_matches.npz"
    ON = f"verified_ratios_{a.evid}.npy" if a.evid else "verified_ratios.npy"
    ZV = f"tri_matches_{a.val}.npz"; OV = f"verified_ratios_{a.val}.npy"
    O = np.load(seq.root / ON) if not a.no_scale else np.zeros((0, 7))

    O_val = np.load(seq.root / OV) if a.validate else None

    V = unobserved_interval(seq) if (a.exclude_gap or a.exclude_post) else None
    allowed = None
    if V is not None:   # GapSLAM owns the unobserved interval: no verified repair inside V +- margin
        lo, hi = max(0, V[0] - V[2]), min(len(P) - 1, V[1] + V[2])
        if a.exclude_post:  # ... and the post-gap segment it re-anchors as one rigid body
            hi = len(P) - 1
        allowed = set(range(1, len(P) - 1)) - set(range(lo, hi + 1))

    def scale_pass(P):
        if not len(O):
            return P, [], []
        lam, J, S = scale_repair(P, O, beta=a.beta, O_val=O_val, spikes=a.spikes, allowed=allowed)
        return np.vstack([P[:1], P[0] + np.cumsum(np.diff(P, axis=0) * np.exp(lam)[:, None], axis=0)]), J, S

    if not a.no_gate:
        cache = seq.root / (f"verified_steps_{a.evid}.npy" if a.evid else "verified_steps.npy")
        if cache.exists():
            ver = list(np.load(cache, allow_pickle=True))
        else:
            ver = verified_steps(seq, tag=a.evid); np.save(cache, np.array(ver, dtype=object), allow_pickle=True)
        if allowed is not None:
            ver = [v if k in allowed else None for k, v in enumerate(ver)]
        c = seq.calib
        Kinv = np.linalg.inv(np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]]))
        z = None if a.no_crosscheck else np.load(seq.root / ZN)
        if a.order == "sgs":   # scale first so frozen / mis-scaled steps become testable by the crossing check
            P, J0, S0 = scale_pass(P); first_pass = [[int(x), float(y)] for x, y in zip(J0, S0)]
        post = None
        if a.hybrid:
            from posterior_repair import substitution_posterior
            pi = substitution_posterior(seq, Rw, P, ev=(f"_{a.evid}" if a.evid else ""))
            post = {int(k): float(v) for k, v in zip(pi["steps"], pi["post"])}
        if a.gate == "dp":
            P, Rw, flag = gate_dp(P, Rw, ver, np.load(seq.root / ZN), Kinv)
        else:
            P, Rw, flag = gate_and_chain(P, Rw, ver, a.tau_dir, a.tau_rot, z=z, Kinv=Kinv, ratio=a.ratio, min_err=a.min_err, post=post)
        if a.len == "ratio" and flag.any() and len(O):
            P, Rw = relength(P, Rw, flag, O)
    P, J, S = scale_pass(P)
    gapfill = []
    if a.gapfill and len(O):
        # fallback evidence: steps that NO raw triplet spans get their scale decided by the SIN-match triplets
        # (jackknifed); everywhere else SIN evidence stays held out for validation.
        Osin = np.load(seq.root / "verified_ratios_sin.npy")
        cover = np.zeros(len(P) - 1, bool)
        for i_, m_ in zip(O[:, 0].astype(int), O[:, 2].astype(int)):
            cover[i_:m_] = True
        allowed = set(np.flatnonzero(~cover).tolist())
        if allowed and len(Osin):
            lam, Jg, Sg = scale_repair(P, Osin, beta=a.beta, allowed=allowed)
            P = np.vstack([P[:1], P[0] + np.cumsum(np.diff(P, axis=0) * np.exp(lam)[:, None], axis=0)])
            gapfill = [[int(x), float(y)] for x, y in zip(Jg, Sg)]
    reverted = []
    if a.validate and flag.any():
        # held-out check of every substituted step on SIN-match evidence (never used for the decisions)
        zv = np.load(seq.root / ZV)
        c = seq.calib
        Kinv = np.linalg.inv(np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]]))
        tt0, P0, q0 = read_tum(src / "trajectory_final.txt"); R0 = Rot.from_quat(q0).as_matrix()
        N = len(P)
        def steps_of(Rw_, P_):
            out = []
            for k in range(N - 1):
                t_ = Rw_[k + 1].T @ (P_[k] - P_[k + 1]); L_ = np.linalg.norm(t_)
                out.append([Rw_[k + 1].T @ Rw_[k], t_ / max(L_, 1e-12), L_])
            return out
        cur = steps_of(Rw, P); dro = steps_of(R0, P0)
        for k in np.flatnonzero(flag):
            alt = list(cur); alt[k] = [dro[k][0], dro[k][1], cur[k][2]]
            e_rep = [crossing_consistency(cur, k, zv, Kinv, N, min_pts=8)[0]]
            e_dro = [crossing_consistency(alt, k, zv, Kinv, N, min_pts=8)[0]]
            m1 = zv[f"m_{k}_1"] if f"m_{k}_1" in zv else np.zeros((0, 2), int)
            if len(m1) >= 8:
                p0_, p1_ = zv[f"kp_{k}"][m1[:, 0]].astype(np.float64), zv[f"kp_{k + 1}"][m1[:, 1]].astype(np.float64)
                e_rep.append(_sampson(cur[k][0], cur[k][1], p0_, p1_, Kinv)); e_dro.append(_sampson(dro[k][0], dro[k][1], p0_, p1_, Kinv))
            er, ed = np.nanmean(e_rep), np.nanmean(e_dro)
            if not (np.isfinite(er) and np.isfinite(ed) and er < ed):
                cur[k] = alt[k]; flag[k] = False; reverted.append(int(k))
        if reverted:
            Rn, Pn = [Rw[0]], [P[0]]
            for Rr_, d_, L_ in cur:
                R1 = Rn[-1] @ Rr_.T; Pn.append(Pn[-1] - R1 @ (d_ * L_)); Rn.append(R1)
            Rw, P = np.array(Rn), np.array(Pn)
    q2 = Rot.from_matrix(Rw).as_quat()
    out = RESULTS / a.seq / a.name / a.run
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for f in ("frame_stats.csv", "console.log"):
        if (src / f).exists():
            shutil.copy(src / f, out / f)
    with (out / "trajectory_final.txt").open("w") as h:
        for t, x, qq in zip(tt, P, q2):
            h.write(f"{t:.9f} {x[0]:.9f} {x[1]:.9f} {x[2]:.9f} {qq[0]:.8f} {qq[1]:.8f} {qq[2]:.8f} {qq[3]:.8f}\n")
    meta = json.loads((src / "run_meta.json").read_text())
    meta.update(method=a.name, base=str(src), tau_dir=a.tau_dir, tau_rot=a.tau_rot, beta=a.beta,
                gated_steps=[int(x) for x in np.flatnonzero(flag)], scale_jumps=[int(x) for x in J],
                scale_sizes=[float(x) for x in S], reverted_by_validation=reverted if a.validate else None, gapfill_jumps=gapfill, first_pass_jumps=first_pass, excluded_gap=(list(map(int, V)) if V is not None else None), ablation=dict(no_scale=a.no_scale, no_gate=a.no_gate))
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"{a.seq} {a.run}: gated {int(flag.sum())} steps {np.flatnonzero(flag).tolist()[:12]}  scale jumps {len(J)}")


if __name__ == "__main__":
    main()
