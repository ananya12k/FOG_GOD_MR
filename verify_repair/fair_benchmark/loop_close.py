#!/usr/bin/env python3
"""Loop closure from the input video only (our module, after GapSLAM): removes accumulated rotation/scale drift.

1. Place recognition (images only): FogFeat-ALIKED descriptors (LVS world W: model ff_no<W>; others: ff_all),
   global descriptor = normalised mean descriptor; every 3rd frame queries earlier frames >= MIN_GAP frames back
   (top-3 by cosine); verified by pretrained LightGlue + essential-matrix RANSAC (>= 40 inliers, >= 30 cheirality).
   A verified loop gives the relative rotation and translation DIRECTION (scale-free) between the two cameras.
2. Drift field: the input trajectory (cam-to-world R_k, centres C_k) is corrected by a smooth world-rotation drift
   w(k) and log-scale drift s(k) (piecewise linear, knots every KN frames, w = s = 0 at frame 0):
      R'_k = Exp(w_k) R_k,   C'_k = C_0 + sum_{j<k} exp(s_j) Exp(w_j) (C_{j+1} - C_j).
   Cost: Cauchy loop residuals (rotation, direction) + Huber smoothness of w, s between knots. Fixed constants.
   Candidate loops are kept only if the trajectory's own drift could explain them (odometry plausibility gate:
   distance < 15% of the path travelled in between, rotation disagreement < 20 deg); this rejects perceptual
   aliasing (symmetric architecture seen through fog), which is otherwise geometrically self-consistent.
3. Model selection: the correction is applied only if >= 3 loops agree (median loop residual after the fit
   < 3 deg rotation and < 0.1 rad direction) and the fit at least halves the median loop residual; otherwise the
   input trajectory is passed through unchanged.
Usage: loop_close.py --seq S --src ffY_gs --run run_01 --name ffYL_gs
"""
import argparse
import json
import shutil
import sys

import cv2
import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

from common import RESULTS, SeqInput, read_tum

sys.path.insert(0, "/scratch/hanvitha/SLAM_Benchmark/scatterfeat")
from lightglue import ALIKED, LightGlue  # noqa: E402
RUNS_DIR = __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "scatterfeat", "runs")  # FogFeat checkpoints: verify_repair/scatterfeat/runs/<name>/last.pt

MIN_GAP, STRIDE, KN = 30, 3, 10
SIG_W, SIG_S = np.radians(0.5), 0.05        # drift smoothness per knot step
SIG_R, SIG_T = np.radians(1.0), np.radians(3.0)


def featw(seqid):
    if seqid.startswith("LVS_"):
        w = next(x for x in ("Cabin", "Forest", "Temple") if seqid.startswith(f"LVS_{x}"))
        return f"ff_no{w}"
    return "ff_all"


@torch.no_grad()
def find_loops(seq, dev="cuda"):
    cache_p = seq.root / "loops_fogfeat.npz"
    if cache_p.exists():
        z = np.load(cache_p); return list(zip(z["a"], z["b"], z["R"], z["t"]))
    ex = ALIKED(max_num_keypoints=2048, detection_threshold=0.0).to(dev).eval()
    ex.load_state_dict(torch.load(f"{RUNS_DIR}/{featw(seq.name if hasattr(seq, 'name') else seq.root.name)}/last.pt", map_location=dev))
    lg = LightGlue(features="aliked").to(dev).eval()
    c = seq.calib; K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])
    N = len(seq.images); idx = list(range(0, N, STRIDE))
    F = {}
    for i in idx:
        g = cv2.imread(seq.images[i], cv2.IMREAD_GRAYSCALE)
        f = ex.extract(torch.from_numpy(cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)).permute(2, 0, 1).float().div(255)[None].to(dev))
        f["image_size"] = torch.tensor([[g.shape[1], g.shape[0]]], device=dev)
        F[i] = f
    Gd = torch.stack([torch.nn.functional.normalize(F[i]["descriptors"][0].mean(0), dim=0) for i in idx])
    loops = []
    for qi, b in enumerate(idx):
        cand = [j for j in range(qi) if b - idx[j] >= MIN_GAP]
        if not cand:
            continue
        sims = (Gd[cand] @ Gd[qi]).cpu().numpy()
        for j in np.argsort(-sims)[:3]:
            a = idx[cand[j]]
            m = lg({"image0": F[a], "image1": F[b]})["matches"][0].cpu().numpy()
            if len(m) < 40:
                continue
            p0 = F[a]["keypoints"][0].cpu().numpy()[m[:, 0]].astype(np.float64)
            p1 = F[b]["keypoints"][0].cpu().numpy()[m[:, 1]].astype(np.float64)
            E, mask = cv2.findEssentialMat(p0, p1, K, cv2.RANSAC, 0.999, 1.0)
            if E is None or E.shape != (3, 3) or mask.sum() < 40:
                continue
            n, R, t, mk = cv2.recoverPose(E, p0, p1, K, mask=mask.copy())
            if mk.sum() < 30:
                continue
            loops.append((a, b, R, t.ravel() / np.linalg.norm(t)))     # x_b = R x_a + t
    np.savez(cache_p, a=np.array([l[0] for l in loops], int), b=np.array([l[1] for l in loops], int),
             R=np.array([l[2] for l in loops]).reshape(-1, 3, 3), t=np.array([l[3] for l in loops]).reshape(-1, 3))
    return loops


def consistent(L, Rw, win=9, thr=8.0, need=1):
    """Cycle-consistency verification (no GT): loop j must agree with loop i through the trajectory's LOCAL
    relative rotations (accurate over a few frames): R_j ~ R(b_i->b_j) R_i R(a_j->a_i). Keep loops with >= need
    consistent partners."""
    keep = []
    for i, (ai, bi, Ri, ti) in enumerate(L):
        n = 0
        for j, (aj, bj, Rj, tj) in enumerate(L):
            if i == j or abs(ai - aj) > win or abs(bi - bj) > win or (ai == aj and bi == bj):
                continue
            pred = (Rw[bj].T @ Rw[bi]) @ Ri @ (Rw[ai].T @ Rw[aj])
            if np.degrees(Rot.from_matrix(Rj.T @ pred).magnitude()) < thr:
                n += 1
        if n >= need:
            keep.append(L[i])
    return keep


def plausible(L, C, Rw, frac=0.15, rmax=20.0):
    """Odometry plausibility gate (no GT): a loop is credible only if the trajectory's own drift could explain it:
    trajectory distance between the two cameras < frac x path length travelled between them, and trajectory vs
    loop relative rotation < rmax deg (rejects perceptual aliasing, e.g. symmetric architecture seen through fog)."""
    cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    keep = []
    for a, b, Rv, tv in L:
        pl = cum[b] - cum[a]
        if pl <= 0:
            continue
        re = np.degrees(Rot.from_matrix(Rv.T @ (Rw[b].T @ Rw[a])).magnitude())
        if np.linalg.norm(C[a] - C[b]) / pl < frac and re < rmax:
            keep.append((a, b, Rv, tv))
    return keep


def apply(x, C, Rw, nk):
    N = len(C)
    W = x[:3 * nk].reshape(nk, 3); S = x[3 * nk:]
    W = np.vstack([np.zeros(3), W]); S = np.r_[0.0, S]                   # knot 0 anchored
    kn = np.arange(nk + 1) * KN
    u = np.arange(N)
    w = np.stack([np.interp(u, kn, W[:, i]) for i in range(3)], 1); s = np.interp(u, kn, S)
    Rd = Rot.from_rotvec(w).as_matrix()
    R2 = Rd @ Rw
    steps = np.einsum("nij,nj->ni", Rd[:-1], np.diff(C, axis=0)) * np.exp(s[:-1])[:, None]
    C2 = np.vstack([C[:1], C[:1] + np.cumsum(steps, 0)])
    return C2, R2, W, S


def loop_res(C2, R2, L):
    a = np.array([l[0] for l in L]); b = np.array([l[1] for l in L])
    Rv = np.stack([l[2] for l in L]); tv = np.stack([l[3] for l in L])
    Rrel = np.transpose(R2[b], (0, 2, 1)) @ R2[a]                        # cam a -> cam b
    rr = Rot.from_matrix(np.transpose(Rv, (0, 2, 1)) @ Rrel).as_rotvec()
    d = np.einsum("nji,nj->ni", R2[b], C2[a] - C2[b])                    # centre of a in cam b
    tp = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
    rt = np.cross(tp, tv)
    return rr, rt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True); ap.add_argument("--src", default="ffY_gs")
    ap.add_argument("--run", default="run_01"); ap.add_argument("--name", default="ffYL_gs")
    a = ap.parse_args()
    seq = SeqInput.load(a.seq); seq.name = a.seq
    src = RESULTS / a.seq / a.src / a.run
    t, C, Q = read_tum(src / "trajectory_final.txt"); Rw = Rot.from_quat(Q).as_matrix(); N = len(C)
    L0 = [l for l in find_loops(seq) if l[1] < N]
    L = plausible(L0, C, Rw)
    info = dict(n_candidates=len(L0), n_loops=len(L), applied=False)
    C2, R2 = C, Rw
    if len(L) >= 3:
        nk = (N - 1) // KN + 1

        def res(x):
            C2_, R2_, W, S = apply(x, C, Rw, nk)
            rr, rt = loop_res(C2_, R2_, L)
            return np.r_[(rr / SIG_R).ravel(), (rt / SIG_T).ravel(), (np.diff(W, axis=0) / SIG_W).ravel(), np.diff(S) / SIG_S]
        x0 = np.zeros(4 * nk)
        rr0, rt0 = loop_res(C, Rw, L)
        e0 = np.median(np.degrees(np.linalg.norm(rr0, axis=1))), np.median(np.linalg.norm(rt0, axis=1))
        sol = least_squares(res, x0, loss="cauchy", f_scale=3.0, max_nfev=200, x_scale=0.05)
        C2_, R2_, _, _ = apply(sol.x, C, Rw, nk)
        rr1, rt1 = loop_res(C2_, R2_, L)
        e1 = np.median(np.degrees(np.linalg.norm(rr1, axis=1))), np.median(np.linalg.norm(rt1, axis=1))
        ok = e1[0] < 3.0 and e1[1] < 0.1 and (e1[0] <= 0.5 * e0[0] or e1[1] <= 0.5 * e0[1])
        info.update(loop_err_before=[float(e0[0]), float(e0[1])], loop_err_after=[float(e1[0]), float(e1[1])], applied=bool(ok))
        if ok:
            C2, R2 = C2_, R2_
    out = RESULTS / a.seq / a.name / a.run; out.mkdir(parents=True, exist_ok=True)
    Qn = Rot.from_matrix(R2).as_quat()
    with open(out / "trajectory_final.txt", "w") as f:
        for ti, x, q in zip(t, C2, Qn):
            f.write(f"{ti:.6f} {x[0]:.6f} {x[1]:.6f} {x[2]:.6f} {q[0]:.8f} {q[1]:.8f} {q[2]:.8f} {q[3]:.8f}\n")
    meta = json.loads((src / "run_meta.json").read_text()); meta.update(method=a.name, base=str(src), loop_closure=info)
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1))
    print(a.seq, a.run, info, flush=True)


if __name__ == "__main__":
    main()
