#!/usr/bin/env python3
"""Verified robust pose-graph repair (VRPG) of a dense monocular SLAM trajectory.

Factors (all relative, convention X_b = R_ab X_a + t_ab, i.e. R_ab = R_b^T R_a, t_ab = R_b^T (x_a - x_b)):
  D  DROID relative poses, spans 1..DSPAN: rotation, translation direction, log length
  V  verified two-view geometry (SP+LightGlue, E-RANSAC, GRIC-selected), spans 1..4: rotation (+ direction
     when GRIC says translation is observable)
  O  verified baseline-ratio triplets (i<k<m): log(|x_m-x_k| / |x_k-x_i|) = o_ikm
Noise: sigma_V (rotation, direction) and sigma_O are estimated per sequence from the data as robust
spreads of the verified-vs-DROID disagreement (DROID is right on most steps). DROID's sigmas are
sigma_V / kappa (kappa: the single hyperparameter, chosen on the dev split). Robust Cauchy loss per
factor block, solved by IRLS.

Inference: steps where V or O contradict D at > 3 sigma are candidates; candidates are grouped into
regions. For each region two hypotheses are optimised over the same factors: H0 initialised from the
current trajectory, H1 initialised from the verified geometry (rotation/direction substituted, scale of
the rest re-estimated from O). The lower robust cost wins (same parameterisation -> plain MAP comparison).
Frames after a region follow its last frame through a Sim(3) attachment with one free log-scale.
No GT is used anywhere.
"""
import argparse
import json
import shutil

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

from common import RESULTS, SeqInput, read_tum

DSPAN = 3
PAD = 4


def rel(Rw, X, a, b):
    Rab = np.einsum("nji,njk->nik", Rw[b], Rw[a])
    tab = np.einsum("nji,nj->ni", Rw[b], X[a] - X[b])
    return Rab, tab


def rotvec_err(Rref, Rest):
    return Rot.from_matrix(np.einsum("nji,njk->nik", Rref, Rest)).as_rotvec()


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


class Factors:
    def __init__(self, seq, Rw0, X0, kappa):
        self.N = len(X0)
        Z = np.load(seq.root / "verified_pairs.npz")
        meta = Z["meta"]
        a = meta[:, 0].astype(int); d = meta[:, 1].astype(int)
        self.Va, self.Vb = a, a + d
        self.VR = np.stack([Z[f"R_{x}_{y}"] for x, y in zip(a, d)]) if len(a) else np.zeros((0, 3, 3))
        self.Vt = np.stack([Z[f"t_{x}_{y}"] for x, y in zip(a, d)]) if len(a) else np.zeros((0, 3))
        self.Vdir = meta[:, 6] > 0
        # DROID factors (fixed references from the original DROID trajectory)
        Da, Db = [], []
        for s in range(1, DSPAN + 1):
            Da += list(range(self.N - s)); Db += list(range(s, self.N))
        self.Da, self.Db = np.array(Da), np.array(Db)
        self.DR, t = rel(Rw0, X0, self.Da, self.Db)
        self.DL = np.linalg.norm(t, axis=1); self.Du = unit(t)
        O = np.load(seq.root / "verified_ratios.npy")
        self.Oi, self.Ok, self.Om, self.Oo = O[:, 0].astype(int), O[:, 1].astype(int), O[:, 2].astype(int), O[:, 3]
        # data-driven noise levels (DROID right on most steps -> disagreement spread = verified noise)
        Rd, td = rel(Rw0, X0, self.Va, self.Vb)
        rdis = np.linalg.norm(rotvec_err(Rd, self.VR), axis=1)
        ddis = np.arccos(np.clip((unit(td) * self.Vt).sum(1), -1, 1))
        self.sVr = max(1.4826 * np.median(rdis), np.radians(0.05))
        self.sVd = max(1.4826 * np.median(ddis[self.Vdir]), np.radians(0.5)) if self.Vdir.any() else np.radians(5)
        dr = np.log(np.linalg.norm(X0[self.Om] - X0[self.Ok], axis=1) + 1e-12) - np.log(np.linalg.norm(X0[self.Ok] - X0[self.Oi], axis=1) + 1e-12)
        self.sO = max(1.4826 * np.median(np.abs(self.Oo - dr)), 0.01) if len(self.Oo) else 0.1
        self.sDr, self.sDd, self.sDL = self.sVr / kappa, self.sVd / kappa, self.sO / kappa
        self.rdis, self.ddis, self.odis = rdis, ddis, self.Oo - dr

    def select(self, lo, hi):
        """Factor index sets whose frames all lie in [lo, hi]."""
        d = (self.Da >= lo) & (self.Db <= hi)
        v = (self.Va >= lo) & (self.Vb <= hi)
        o = (self.Oi >= lo) & (self.Om <= hi)
        return np.flatnonzero(d), np.flatnonzero(v), np.flatnonzero(o)

    def blocks(self, Rw, X, sel, off=0):
        """Normalised residual blocks: list of (n, dim) arrays. Rw, X may be a slice starting at frame `off`."""
        d, v, o = sel
        out = []
        if len(d):
            R, t = rel(Rw, X, self.Da[d] - off, self.Db[d] - off)
            er = rotvec_err(self.DR[d], R) / self.sDr
            ed = (unit(t) - self.Du[d]) / self.sDd
            el = (np.log(np.linalg.norm(t, axis=1) + 1e-12) - np.log(self.DL[d] + 1e-12))[:, None] / self.sDL
            out.append(np.hstack([er, ed, el]))
        if len(v):
            R, t = rel(Rw, X, self.Va[v] - off, self.Vb[v] - off)
            er = rotvec_err(self.VR[v], R) / self.sVr
            ed = (unit(t) - self.Vt[v]) / self.sVd * self.Vdir[v][:, None]
            out.append(np.hstack([er, ed]))
        if len(o):
            i_, k_, m_ = self.Oi[o] - off, self.Ok[o] - off, self.Om[o] - off
            r = (np.log(np.linalg.norm(X[m_] - X[k_], axis=1) + 1e-12)
                 - np.log(np.linalg.norm(X[k_] - X[i_], axis=1) + 1e-12) - self.Oo[o]) / self.sO
            out.append(r[:, None])
        return out


def cauchy_cost(blocks, c):
    return float(sum((c ** 2 * np.log1p((b ** 2).sum(1) / c ** 2)).sum() for b in blocks))


class Window:
    """Free poses for frames s..e, prefix fixed, suffix (> e) Sim(3)-attached to frame e with log-scale ell.
    Works on the local slice [lo, hi] (all factors of the window live there)."""

    def __init__(self, F, Rw, X, s, e):
        self.F, self.s, self.e = F, s, e
        self.lo, self.hi = max(0, s - PAD), min(F.N - 1, e + PAD)
        self.sel = F.select(self.lo, self.hi)
        self.n = e - s + 1
        self.Rl, self.Xl = Rw[self.lo:self.hi + 1].copy(), X[self.lo:self.hi + 1].copy()
        self.ls, self.le = s - self.lo, e - self.lo

    @staticmethod
    def attach(Rold, Xold, Re_old, xe_old, Re_new, xe_new, ell):
        A = Re_new @ Re_old.T
        return np.einsum("ij,njk->nik", A, Rold), xe_new + np.exp(ell) * (Xold - xe_old) @ A.T

    def apply(self, p, Rinit):
        n, ls, le = self.n, self.ls, self.le
        w = p[:3 * n].reshape(n, 3); x = p[3 * n:6 * n].reshape(n, 3); ell = p[-1]
        Rl, Xl = self.Rl.copy(), self.Xl.copy()
        Rl[ls:le + 1] = np.einsum("nij,njk->nik", Rinit, Rot.from_rotvec(w).as_matrix())
        Xl[ls:le + 1] = x
        if le + 1 < len(Rl):
            Rl[le + 1:], Xl[le + 1:] = self.attach(self.Rl[le + 1:], self.Xl[le + 1:], self.Rl[le], self.Xl[le], Rl[le], Xl[le], ell)
        return Rl, Xl

    def cost(self, p, Rinit, c):
        Rl, Xl = self.apply(p, Rinit)
        return cauchy_cost(self.F.blocks(Rl, Xl, self.sel, self.lo), c)

    def solve(self, Rinit, Xinit, c=2.0, irls=3):
        n = self.n
        p = np.r_[np.zeros(3 * n), Xinit.ravel(), 0.0]
        for _ in range(irls):
            Rl, Xl = self.apply(p, Rinit)
            W = [1.0 / np.sqrt(1.0 + (b ** 2).sum(1) / c ** 2) for b in self.F.blocks(Rl, Xl, self.sel, self.lo)]

            def f(q):
                Rq, Xq = self.apply(q, Rinit)
                return np.concatenate([(bq * w[:, None]).ravel() for bq, w in zip(self.F.blocks(Rq, Xq, self.sel, self.lo), W)])
            p = least_squares(f, p, method="trf", x_scale="jac", max_nfev=25).x
        return p, self.cost(p, Rinit, c)

    def commit(self, p, Rinit, Rw, X):
        """Write the solution into the full trajectory (window frames + Sim(3)-attached suffix)."""
        n, s, e = self.n, self.s, self.e
        w = p[:3 * n].reshape(n, 3); x = p[3 * n:6 * n].reshape(n, 3); ell = p[-1]
        Rw, X = Rw.copy(), X.copy()
        Re_old, xe_old = Rw[e].copy(), X[e].copy()
        Rw[s:e + 1] = np.einsum("nij,njk->nik", Rinit, Rot.from_rotvec(w).as_matrix())
        X[s:e + 1] = x
        if e + 1 < len(X):
            Rw[e + 1:], X[e + 1:] = self.attach(Rw[e + 1:], X[e + 1:], Re_old, xe_old, Rw[e], X[e], ell)
        return Rw, X


def candidates(F, Rw0, X0, nsig=3.0):
    """Steps contradicted by verified evidence at > nsig sigma (rotation, direction or scale ratio)."""
    N = F.N
    bad = np.zeros(N - 1, bool)
    m1 = F.Vb - F.Va == 1
    bad[F.Va[m1 & (F.rdis > nsig * F.sVr)]] = True
    bad[F.Va[m1 & F.Vdir & (F.ddis > nsig * F.sVd)]] = True
    # scale: per step, robust mean of ratio disagreement over triplets whose span contains the step
    if len(F.Oo):
        acc = [[] for _ in range(N - 1)]
        for j, (i, m) in enumerate(zip(F.Oi, F.Om)):
            for t in range(i, m):
                acc[t].append(F.odis[j])
        for t in range(N - 1):
            if len(acc[t]) >= 5 and abs(np.median(acc[t])) > nsig * F.sO / np.sqrt(len(acc[t])) * 1.2533 \
                    and abs(np.median(acc[t])) > nsig * F.sO / np.sqrt(5):
                bad[t] = True
    return bad


def regions(bad, gap=3, maxlen=6):
    """Group contradicted steps (gaps <= gap); long groups are split into consecutive chunks of <= maxlen
    steps, processed in order (each chunk starts from the already-repaired previous one)."""
    idx = np.flatnonzero(bad)
    out = []
    for k in idx:
        if out and k - out[-1][1] <= gap and k - out[-1][0] < maxlen:
            out[-1][1] = k
        else:
            out.append([k, k])
    return out


def verified_init(F, Rw, X, s, e):
    """H1 init for frames s..e: chain span-1 verified models (rotation, direction) from frame s-1 with
    the local median DROID step length; steps without a verified model keep the current relative pose."""
    Rn, Xn = Rw.copy(), X.copy()
    key = {(a, b): j for j, (a, b) in enumerate(zip(F.Va, F.Vb))}
    L = np.median(F.DL[(F.Db - F.Da) == 1][max(0, s - 10):e + 10])
    for k in range(max(s, 1), e + 1):
        j = key.get((k - 1, k))
        if j is None:
            Rr = Rw[k].T @ Rw[k - 1]; t = Rw[k].T @ (X[k - 1] - X[k])
        else:
            Rr = F.VR[j]; t = (F.Vt[j] if F.Vdir[j] else unit(Rw[k].T @ (X[k - 1] - X[k]))) * L
        Rn[k] = Rn[k - 1] @ Rr.T
        Xn[k] = Xn[k - 1] - Rn[k] @ t
    return Rn[s:e + 1], Xn[s:e + 1]


def repair(seq, Rw0, X0, kappa=5.0, c=2.0, log=None):
    F = Factors(seq, Rw0, X0, kappa)
    bad = candidates(F, Rw0, X0)
    Rw, X = Rw0.copy(), X0.copy()
    decisions = []
    for k0, k1 in regions(bad):
        s, e = max(1, k0 - 1), min(F.N - 1, k1 + 2)       # free frames around the contradicted steps
        W = Window(F, Rw, X, s, e)
        Rh0 = Rw[s:e + 1].copy()
        p0, c0 = W.solve(Rh0, X[s:e + 1].copy(), c=c)
        Rh1, Xi = verified_init(F, Rw, X, s, e)
        p1, c1 = W.solve(Rh1, Xi, c=c)
        pick = 1 if c1 < c0 else 0
        Rw, X = W.commit(p1, Rh1, Rw, X) if pick else W.commit(p0, Rh0, Rw, X)
        decisions.append(dict(steps=[int(k0), int(k1)], cost_h0=c0, cost_h1=c1, pick=pick))
    info = dict(sVr_deg=float(np.degrees(F.sVr)), sVd_deg=float(np.degrees(F.sVd)), sO=float(F.sO),
                n_candidates=int(bad.sum()), regions=decisions)
    return Rw, X, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--src", default="droid")
    ap.add_argument("--run", default="run_01")
    ap.add_argument("--name", default="vrpg")
    ap.add_argument("--kappa", type=float, default=5.0)
    ap.add_argument("--c", type=float, default=2.0)
    a = ap.parse_args()
    seq = SeqInput.load(a.seq)
    src = RESULTS / a.seq / a.src / a.run
    tt, X0, q = read_tum(src / "trajectory_final.txt")
    assert len(tt) == len(seq.timestamps)
    Rw0 = Rot.from_quat(q).as_matrix()
    Rw, X, info = repair(seq, Rw0, X0, kappa=a.kappa, c=a.c)
    out = RESULTS / a.seq / a.name / a.run
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for f in ("frame_stats.csv", "console.log"):
        if (src / f).exists():
            shutil.copy(src / f, out / f)
    q2 = Rot.from_matrix(Rw).as_quat()
    with (out / "trajectory_final.txt").open("w") as h:
        for t, x, qq in zip(tt, X, q2):
            h.write(f"{t:.9f} {x[0]:.9f} {x[1]:.9f} {x[2]:.9f} {qq[0]:.8f} {qq[1]:.8f} {qq[2]:.8f} {qq[3]:.8f}\n")
    meta = json.loads((src / "run_meta.json").read_text())
    meta.update(method=a.name, base=str(src), kappa=a.kappa, c=a.c, vrpg=info)
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2))
    n1 = sum(r["pick"] for r in info["regions"])
    print(f"{a.seq} {a.run}: sigmas rot {info['sVr_deg']:.2f}deg dir {info['sVd_deg']:.2f}deg ratio {info['sO']:.3f} | "
          f"candidates {info['n_candidates']} regions {len(info['regions'])} H1 chosen {n1}")


if __name__ == "__main__":
    main()
