#!/usr/bin/env python3
"""Verified scale repair: remove scale breaks from a monocular SLAM trajectory using SLAM-independent
baseline-ratio observations from the robust feature-matching module (verified_scale.py).

Observation j (triplet i<k<m): o_j = log(|B_km| / |B_ik|) measured from images only.
Model: per-step log-scale correction lam_t, corrected steps exp(lam_t) * d_t (rotations untouched).
Residual: r_j(lam) = log(|B'_km| / |B'_ik|) - o_j, weight w_j = 1 / (mad_j^2 + s0^2).
Prior: lam is piecewise constant (sparse jumps). Greedy forward selection: a jump at step t only affects
triplets whose span contains t, so its robust cost gain is evaluated exactly on a grid of jump sizes;
accepted if gain > beta and |delta| >= min_jump; accepted jumps are refit jointly. No GT is used.
"""
import argparse
import json
import shutil

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

from common import RESULTS, SeqInput, read_tum


def cauchy(r, c):
    return np.log1p((r / c) ** 2)


class Problem:
    def __init__(self, P, O, s0=0.03, c=2.0):
        self.D = np.diff(P, axis=0)
        self.T = len(self.D)
        self.i, self.k, self.m = O[:, 0].astype(int), O[:, 1].astype(int), O[:, 2].astype(int)
        self.o = O[:, 3]
        self.sw = 1.0 / np.sqrt(O[:, 5] ** 2 + s0 ** 2)  # sqrt weight (whitening)
        self.c = c
        self.cum0 = np.vstack([np.zeros(3), np.cumsum(self.D, axis=0)])
        # triplets touching each step
        self.touch = [[] for _ in range(self.T)]
        for j, (a, b) in enumerate(zip(self.i, self.m)):
            for t in range(a, b):
                self.touch[t].append(j)
        self.touch = [np.array(x, int) for x in self.touch]

    def positions(self, lam):
        return np.vstack([np.zeros(3), np.cumsum(self.D * np.exp(lam)[:, None], axis=0)])

    def resid(self, lam, sel=None):
        X = self.positions(lam)
        i, k, m, o = (self.i, self.k, self.m, self.o) if sel is None else (self.i[sel], self.k[sel], self.m[sel], self.o[sel])
        nb = np.linalg.norm(X[m] - X[k], axis=1) + 1e-12
        na = np.linalg.norm(X[k] - X[i], axis=1) + 1e-12
        return np.log(nb / na) - o

    def cost(self, lam, sel=None):
        sw = self.sw if sel is None else self.sw[sel]
        return float(cauchy(sw * self.resid(lam, sel), self.c).sum())

    def gain_at(self, lam, t, grid, drop_frame=None):
        sel = self.touch[t]
        if drop_frame is not None:  # jackknife: ignore every triplet that uses this frame
            sel = sel[(self.i[sel] != drop_frame) & (self.k[sel] != drop_frame) & (self.m[sel] != drop_frame)]
        if len(sel) < 3:
            return 0.0, 0.0
        X = self.positions(lam)
        i, k, m, o, sw = self.i[sel], self.k[sel], self.m[sel], self.o[sel], self.sw[sel]
        # exact: a jump delta at step t scales every step >= t; only vectors spanning t change
        def seg(a, b):
            # split vector X[b]-X[a] into part before t and part from t on
            lo = np.minimum(np.maximum(a, 0), t); hi = np.minimum(b, t)
            pre = X[np.maximum(hi, a)] - X[a]
            post = X[b] - X[np.maximum(hi, a)]
            return pre, post
        pa, qa = seg(i, k); pb, qb = seg(k, m)
        base = cauchy(sw * (np.log((np.linalg.norm(pb + qb, axis=1) + 1e-12) / (np.linalg.norm(pa + qa, axis=1) + 1e-12)) - o), self.c).sum()
        e = np.exp(grid)[:, None, None]
        nb = np.linalg.norm(pb[None] + e * qb[None], axis=2) + 1e-12
        na = np.linalg.norm(pa[None] + e * qa[None], axis=2) + 1e-12
        costs = cauchy(sw[None] * (np.log(nb / na) - o[None]), self.c).sum(1)
        j = int(np.argmin(costs))
        return float(base - costs[j]), float(grid[j])

    def gain_spike(self, lam, t, grid, drop_frame=None, L=1):
        """Like gain_at, but for a short transient burst: only steps t..t+L-1 are rescaled by exp(delta)
        (equivalent to a jump +delta at t and -delta at t+L)."""
        sel = np.unique(np.concatenate([self.touch[j] for j in range(t, min(t + L, self.T))]))
        if drop_frame is not None:
            sel = sel[(self.i[sel] != drop_frame) & (self.k[sel] != drop_frame) & (self.m[sel] != drop_frame)]
        if len(sel) < 3:
            return 0.0, 0.0
        X = self.positions(lam)
        i, k, m, o, sw = self.i[sel], self.k[sel], self.m[sel], self.o[sel], self.sw[sel]
        def seg(a, b):
            # split X[b]-X[a] into the part from steps t..t+L-1 (mid) and the rest
            lo = np.maximum(a, t); hi = np.minimum(b, t + L)
            mid = np.where((hi > lo)[:, None], X[np.clip(hi, 0, len(X) - 1)] - X[np.clip(lo, 0, len(X) - 1)], 0.0)
            return (X[b] - X[a]) - mid, mid
        ra, ma = seg(i, k); rb, mb = seg(k, m)
        base = cauchy(sw * (np.log((np.linalg.norm(rb + mb, axis=1) + 1e-12) / (np.linalg.norm(ra + ma, axis=1) + 1e-12)) - o), self.c).sum()
        e = np.exp(grid)[:, None, None]
        nb = np.linalg.norm(rb[None] + e * mb[None], axis=2) + 1e-12
        na = np.linalg.norm(ra[None] + e * ma[None], axis=2) + 1e-12
        costs = cauchy(sw[None] * (np.log(nb / na) - o[None]), self.c).sum(1)
        j = int(np.argmin(costs))
        return float(base - costs[j]), float(grid[j])


def lam_of(T, jumps, sizes):
    lam = np.zeros(T)
    for t, d in zip(jumps, sizes):
        lam[t:] += d
    return lam


def jackknife_ok(pr, lam, t, d, grid, beta, span=4, spike=0):
    """A jump must not be explained by any single frame: with all triplets using frame f removed (each f
    within the triplet reach of step t), the jump must still have the same sign, |delta| >= half of d, and
    gain > beta."""
    for f in range(max(0, t - span), min(pr.T + 1, t + max(spike, 1) + span)):
        g, dd = pr.gain_spike(lam, t, grid, drop_frame=f, L=spike) if spike else pr.gain_at(lam, t, grid, drop_frame=f)
        if g < beta or np.sign(dd) != np.sign(d) or abs(dd) < 0.5 * abs(d):
            return False
    return True


def heldout_gain(prv, lam, t, d, spike=0):
    """Robust cost decrease on held-out triplets (spanning the change) when adding jump d at t
    (or a burst of spike steps)."""
    span = range(t, min(t + max(spike, 1), len(prv.touch)))
    sel = np.unique(np.concatenate([prv.touch[j] for j in span])) if len(span) else np.zeros(0, int)
    if len(sel) < 3:
        return None
    e = np.zeros_like(lam)
    if spike:
        e[t:t + spike] = d
    else:
        e[t:] = d
    return prv.cost(lam, sel) - prv.cost(lam + e, sel)


def repair(P, O, beta=10.0, min_jump=0.1, max_jumps=30, s0=0.03, jackknife=True, O_val=None, allowed=None, spikes=False):
    pr = Problem(P, O, s0=s0)
    prv = Problem(P, O_val, s0=s0) if O_val is not None and len(O_val) else None
    grid = np.linspace(-6.0, 6.0, 481)
    jumps, sizes, rejected = [], [], set()
    for _ in range(4 * max_jumps):
        if len(jumps) >= max_jumps:
            break
        lam = lam_of(pr.T, jumps, sizes)
        best = (0.0, None, 0.0, 0)
        for t in (range(1, pr.T) if allowed is None else sorted(allowed)):
            if t in jumps or t in rejected or t < 1 or t >= pr.T:
                continue
            g, d = pr.gain_at(lam, t, grid)
            if g > best[0] and abs(d) >= min_jump:
                best = (g, t, d, 0)
            if spikes:
                for Lb in range(1, 5):   # transient bursts of 1..4 steps
                    if t + Lb >= pr.T or any(j in jumps for j in range(t, t + Lb + 1)):
                        break
                    g, d = pr.gain_spike(lam, t, grid, L=Lb)
                    if g > best[0] and abs(d) >= min_jump:
                        best = (g, t, d, Lb)
        if best[1] is None or best[0] < beta:
            break
        sp = best[3]
        if jackknife and not jackknife_ok(pr, lam, best[1], best[2], grid, beta, spike=sp):
            rejected.add(best[1]); continue
        if prv is not None:  # held-out evidence must not contradict the change (no held-out evidence -> reject)
            hg = heldout_gain(prv, lam, best[1], best[2], spike=sp)
            if hg is None or hg <= 0:
                rejected.add(best[1]); continue
        jumps.append(best[1]); sizes.append(best[2])
        if sp:  # transient burst = +d at t and -d at t+L
            jumps.append(best[1] + sp); sizes.append(-best[2])
        f = lambda s: np.sqrt(2 * cauchy(pr.sw * pr.resid(lam_of(pr.T, jumps, s)), pr.c))
        sizes = list(least_squares(f, np.array(sizes, float), bounds=(-6.0, 6.0)).x)
        keep = [abs(x) >= min_jump for x in sizes]
        jumps = [a for a, kk in zip(jumps, keep) if kk]; sizes = [b for b, kk in zip(sizes, keep) if kk]
    return lam_of(pr.T, jumps, sizes), jumps, sizes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--src", default="droid")
    ap.add_argument("--run", default="run_01")
    ap.add_argument("--name", default="vsr")
    ap.add_argument("--beta", type=float, default=10.0)
    ap.add_argument("--min-jump", type=float, default=0.1)
    a = ap.parse_args()
    seq = SeqInput.load(a.seq)
    src = RESULTS / a.seq / a.src / a.run
    tt, P, q = read_tum(src / "trajectory_final.txt")
    assert len(tt) == len(seq.timestamps)
    O = np.load(seq.root / "verified_ratios.npy")
    lam, J, S = repair(P, O, beta=a.beta, min_jump=a.min_jump) if len(O) else (np.zeros(len(P) - 1), [], [])
    Pc = np.vstack([P[:1], P[0] + np.cumsum(np.diff(P, axis=0) * np.exp(lam)[:, None], axis=0)])
    out = RESULTS / a.seq / a.name / a.run
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for f in ("frame_stats.csv", "console.log"):
        if (src / f).exists():
            shutil.copy(src / f, out / f)
    with (out / "trajectory_final.txt").open("w") as h:
        for t, x, qq in zip(tt, Pc, q):
            h.write(f"{t:.9f} {x[0]:.9f} {x[1]:.9f} {x[2]:.9f} {qq[0]:.8f} {qq[1]:.8f} {qq[2]:.8f} {qq[3]:.8f}\n")
    meta = json.loads((src / "run_meta.json").read_text())
    meta.update(method=a.name, base=str(src), observations=int(len(O)), beta=a.beta, min_jump=a.min_jump,
                jumps=[int(x) for x in J], sizes=[float(x) for x in S])
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"{a.seq} {a.run}: obs {len(O)} jumps {list(zip(J, np.round(S, 2)))}")


if __name__ == "__main__":
    main()
