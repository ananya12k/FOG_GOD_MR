#!/usr/bin/env python3
"""Posterior-gated relative-pose re-chaining (PGR) of a dense monocular SLAM trajectory.

Each step k -> k+1 of the SLAM trajectory is described by its relative rotation R_k, translation direction
u_k and log step-length change dl_k = log L_k - log L_{k-1}. Each component is kept from the SLAM unless the
posterior probability that the SLAM step failed AND the verified evidence is reliable exceeds 1/2, in which
case the verified estimate is used. The trajectory is then re-chained from the per-step relative poses.

Verified evidence (images only, verified_pairs.py / verified_scale.py):
  * span-1 two-view model (R^V_k, u^V_k), E-RANSAC + cheirality, GRIC-selected;
  * its independent three-view self-consistency c_k: rotation composition and translation coplanarity
    with the other verified models of the triplets (k-1,k,k+1) / (k,k+1,k+2) (min over the two);
  * baseline-ratio observations o_ikm; for step k, dl^V_k = median of o over triplets (k-1, k, k+1).

Unsupervised per-sequence noise models (EM, no thresholds):
  P(SLAM failed | a_k)    a_k = DROID-vs-verified angle (max of direction and scaled rotation disagreement);
                          mixture of half-normal (verified noise, scale learned) and the sphere-uniform
                          density of a random direction, p(a) = sin(a)/2 on [0, pi].
  P(verified ok | c_k)    mixture of half-normal (consistent) and uniform on [0, pi/2].
  P(length failed | e_k)  e_k = dl_k - dl^V_k; mixture of normal (scale learned) and a broad Laplace.
Decision: substitute iff P(failed) * P(verified ok) > 0.5 (MAP). No GT is used.
"""
import argparse
import json
import shutil

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from common import RESULTS, SeqInput, read_tum


def ang(a, b):
    return np.arccos(np.clip((a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12), -1, 1))


def em_halfnormal_vs(x, outlier_pdf, iters=100, pi0=0.1):
    """Two-component EM on x >= 0: inlier half-normal(sigma) vs fixed outlier density. Returns P(outlier|x)."""
    x = np.asarray(x, float)
    if len(x) < 10:
        return np.zeros_like(x), np.nan, 0.0
    s = 1.4826 * np.median(x) + 1e-6
    pi = pi0
    po = outlier_pdf(x)
    for _ in range(iters):
        pin = np.sqrt(2 / np.pi) / s * np.exp(-0.5 * (x / s) ** 2)
        w = pi * po / (pi * po + (1 - pi) * pin + 1e-300)
        s_new = np.sqrt(((1 - w) * x ** 2).sum() / max((1 - w).sum(), 1e-9)) + 1e-6
        pi_new = float(np.clip(w.mean(), 1e-4, 0.5))
        if abs(s_new - s) < 1e-9 and abs(pi_new - pi) < 1e-9:
            break
        s, pi = s_new, pi_new
    return w, s, pi


def em_normal_vs_laplace(x, b=1.0, iters=100, pi0=0.1):
    x = np.asarray(x, float)
    if len(x) < 10:
        return np.zeros_like(x), np.nan, 0.0
    s = 1.4826 * np.median(np.abs(x)) + 1e-6
    pi = pi0
    po = np.exp(-np.abs(x) / b) / (2 * b)
    for _ in range(iters):
        pin = np.exp(-0.5 * (x / s) ** 2) / (np.sqrt(2 * np.pi) * s)
        w = pi * po / (pi * po + (1 - pi) * pin + 1e-300)
        s_new = np.sqrt(((1 - w) * x ** 2).sum() / max((1 - w).sum(), 1e-9)) + 1e-6
        pi_new = float(np.clip(w.mean(), 1e-4, 0.5))
        if abs(s_new - s) < 1e-9 and abs(pi_new - pi) < 1e-9:
            break
        s, pi = s_new, pi_new
    return w, s, pi


def sphere_uniform(a):
    return np.sin(np.clip(a, 1e-6, np.pi)) / 2.0


def uniform_halfpi(c):
    return np.full_like(c, 2.0 / np.pi)


def substitution_posterior(seq, Rw, X, ev=""):
    """P(SLAM step failed) * P(verified model reliable) for every step with a span-1 verified model."""
    _, _, info = repair(seq, Rw, X, ev=ev, posterior_only=True)
    return info


def repair(seq, Rw, X, ev="", posterior_only=False):
    N = len(X)
    Z = np.load(seq.root / f"verified_pairs{ev}.npz")
    M = Z["meta"]
    have = {(int(a), int(d)): bool(u) for a, d, _, _, _, _, u in M}
    O = np.load(seq.root / f"verified_ratios{ev}.npy")
    # SLAM relative poses
    Rr = np.einsum("nji,njk->nik", Rw[1:], Rw[:-1])                    # cam k -> cam k+1
    t = np.einsum("nji,nj->ni", Rw[1:], X[:-1] - X[1:])
    L = np.linalg.norm(t, axis=1)
    u = t / (L[:, None] + 1e-12)
    T = N - 1
    # ---- rotation / direction gate ----
    ks = [k for k in range(T) if (k, 1) in have and have[(k, 1)] and L[k] > 1e-9]
    ks = np.array(ks, int)
    Rv = np.stack([Z[f"R_{k}_1"] for k in ks]) if len(ks) else np.zeros((0, 3, 3))
    uv = np.stack([Z[f"t_{k}_1"] for k in ks]) if len(ks) else np.zeros((0, 3))
    a_dir = ang(u[ks], uv)
    a_rot = Rot.from_matrix(np.einsum("nji,njk->nik", Rr[ks], Rv)).magnitude() if len(ks) else np.zeros(0)
    # self-consistency of the verified model (independent RANSAC fits of overlapping pairs)
    def cons(k):
        best = np.inf
        for a in (k - 1, k):
            if all((a + o, d) in have for o, d in ((0, 1), (1, 1), (0, 2))):
                R1, t1 = Z[f"R_{a}_1"], Z[f"t_{a}_1"]
                R2, t2 = Z[f"R_{a + 1}_1"], Z[f"t_{a + 1}_1"]
                R3, t3 = Z[f"R_{a}_2"], Z[f"t_{a}_2"]
                rc = Rot.from_matrix((R2 @ R1).T @ R3).magnitude()
                n = np.cross(R2 @ t1, t2)
                cop = np.arcsin(np.clip(abs(n @ t3) / (np.linalg.norm(n) + 1e-12), 0, 1))
                best = min(best, max(rc, cop))
        return best
    c = np.array([cons(k) for k in ks])
    has_c = np.isfinite(c)
    # failure posterior: combine direction and rotation disagreement into one angle (rotation scaled to
    # the direction noise level so both are in units of the verified model's own spread)
    _, s_rot_raw, _ = em_halfnormal_vs(a_rot, sphere_uniform)
    _, s_dir_raw, _ = em_halfnormal_vs(a_dir, sphere_uniform)
    scale = (s_dir_raw / s_rot_raw) if (np.isfinite(s_rot_raw) and s_rot_raw > 0) else 1.0
    a = np.minimum(np.maximum(a_dir, a_rot * scale), np.pi)
    p_fail, s_a, pi_a = em_halfnormal_vs(a, sphere_uniform)
    p_bad_v = np.ones(len(ks))
    if has_c.sum() >= 10:
        w_c, s_c, pi_c = em_halfnormal_vs(np.minimum(c[has_c], np.pi / 2), uniform_halfpi)
        p_bad_v[has_c] = w_c
    p_ok_v = 1 - p_bad_v
    sub = p_fail * p_ok_v > 0.5
    if posterior_only:
        return None, None, dict(steps=ks, post=p_fail * p_ok_v, R=Rv, t=uv)
    Rr2, u2 = Rr.copy(), u.copy()
    Rr2[ks[sub]] = Rv[sub]
    u2[ks[sub]] = uv[sub]
    # ---- lengths of substituted steps (local: no other step changes) ----
    # A failed SLAM step's length is unreliable too. Its length is re-estimated from the verified baseline
    # ratios to its non-substituted neighbours: L_k = L_{k-1} exp(o_{k-1,k,k+1}) and L_k = L_{k+1} exp(-o_{k,k+1,k+2});
    # robust median of what is available, else the local median SLAM step length. Every other step keeps its
    # SLAM length, so a substitution can never rescale the rest of the trajectory.
    ratio = {}
    for i, k, m, o in O[:, :4]:
        if k - i == 1 and m - k == 1:
            ratio.setdefault(int(k), []).append(o)          # o = log(L_k / L_{k-1})
    subset = set(ks[sub].tolist())
    L2 = L.copy()
    for k in sorted(subset):
        cand = []
        if k - 1 >= 0 and (k - 1) not in subset and k in ratio:
            cand.append(np.log(L[k - 1] + 1e-12) + np.median(ratio[k]))
        if k + 1 < T and (k + 1) not in subset and (k + 1) in ratio:
            cand.append(np.log(L[k + 1] + 1e-12) - np.median(ratio[k + 1]))
        if cand:
            L2[k] = float(np.exp(np.median(cand)))
        else:
            nb = [L[j] for j in range(max(0, k - 5), min(T, k + 6)) if j not in subset]
            L2[k] = float(np.median(nb)) if nb else L[k]
    s_l = np.nan
    # re-chain
    Rn = np.empty_like(Rw); Xn = np.empty_like(X)
    Rn[0], Xn[0] = Rw[0], X[0]
    for k in range(T):
        Rn[k + 1] = Rn[k] @ Rr2[k].T
        Xn[k + 1] = Xn[k] - Rn[k + 1] @ (u2[k] * L2[k])
    info = dict(n_dir_checked=int(len(ks)), n_dir_sub=int(sub.sum()), dir_noise_deg=float(np.degrees(s_a)),
                dir_fail_rate=float(pi_a), dir_sub_steps=[int(x) for x in ks[sub]])
    return Rn, Xn, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--src", default="droid")
    ap.add_argument("--run", default="run_01")
    ap.add_argument("--name", default="pgr")
    ap.add_argument("--evidence", default="", help="'' = raw matches, '_u' = raw + SIN-normalised matches")
    ap.add_argument("--no-scale", action="store_true", help="ablation: no jackknifed scale-break repair after re-chaining")
    a = ap.parse_args()
    seq = SeqInput.load(a.seq)
    src = RESULTS / a.seq / a.src / a.run
    tt, X, q = read_tum(src / "trajectory_final.txt")
    assert len(tt) == len(seq.timestamps)
    Rw = Rot.from_quat(q).as_matrix()
    Rn, Xn, info = repair(seq, Rw, X, ev=a.evidence)
    if not a.no_scale:
        from scale_repair import repair as scale_repair
        O = np.load(seq.root / f"verified_ratios{a.evidence}.npy")
        if len(O):
            lam, J, S = scale_repair(Xn, O)
            Xn = np.vstack([Xn[:1], Xn[0] + np.cumsum(np.diff(Xn, axis=0) * np.exp(lam)[:, None], axis=0)])
            info.update(scale_jumps=[int(x) for x in J], scale_sizes=[float(x) for x in S])
    out = RESULTS / a.seq / a.name / a.run
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for f in ("frame_stats.csv", "console.log"):
        if (src / f).exists():
            shutil.copy(src / f, out / f)
    q2 = Rot.from_matrix(Rn).as_quat()
    with (out / "trajectory_final.txt").open("w") as h:
        for t_, x, qq in zip(tt, Xn, q2):
            h.write(f"{t_:.9f} {x[0]:.9f} {x[1]:.9f} {x[2]:.9f} {qq[0]:.8f} {qq[1]:.8f} {qq[2]:.8f} {qq[3]:.8f}\n")
    meta = json.loads((src / "run_meta.json").read_text())
    meta.update(method=a.name, base=str(src), pgr=info)
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"{a.seq} {a.run}: substituted {info['n_dir_sub']}/{info['n_dir_checked']} steps (verified noise {info['dir_noise_deg']:.1f}deg, "
          f"failure rate {info['dir_fail_rate']:.3f})")


if __name__ == "__main__":
    main()
