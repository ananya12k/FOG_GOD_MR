#!/usr/bin/env python3
"""Information-gap re-anchoring for dense monocular SLAM (prototype, offline back-end on DROID output).

Dense smoke creates an information gap in which monocular scale is unobservable: DROID stays locally
accurate on both sides but the scale/pose LINK across the gap breaks. Instead of smoothing that error
along the trajectory (standard pose-graph loop closure), we model it as a discrete break:

  1. low-visibility interval V from image statistics only (dark-channel transmission, no GT);
  2. cross-gap place recognition: post-gap frames vs pre-gap frames (SuperPoint+LightGlue, E-RANSAC);
  3. each verified pair gives relative rotation and translation DIRECTION (scale-free);
  4. for each candidate cut c in V, fit a Sim(3) S_c applied to frames after c so that the cross-gap
     constraints hold; choose the cut with minimum robust residual (geometric, threshold-free);
  5. frames inside the gap after the cut are carried along with S_c.

Inputs: DROID trajectory_final.txt (original, unmodified DROID run) and the manifest images.
Output: a new run dir with the re-anchored trajectory, scored by the unchanged evaluator.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, "/scratch/hanvitha/SLAM_Benchmark/scatterfeat")
from common import RESULTS, SeqInput, read_tum  # noqa: E402
from lightglue import LightGlue  # noqa: E402
from lightglue.superpoint import SuperPoint  # noqa: E402
from model import load_superpoint_from_onnx  # noqa: E402

ONNX = "/scratch/hanvitha/SLAM_Benchmark/Rover-SLAM/onnxmodel/superpoint.onnx"


def write_passthrough(a, seq, reason):
    out = RESULTS / a.seq / a.name / a.run
    if out.exists():
        shutil.rmtree(out)
    src = RESULTS / a.seq / a.src / a.run
    shutil.copytree(src, out)
    meta = json.loads((out / "run_meta.json").read_text())
    meta.update(method=a.name, base=str(src), reanchor="none", reason=reason)
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print("passthrough:", reason, "->", out, flush=True)


def write_tail(a, seq, P, Rw, g0, N):
    """Unobserved interval reaching the end of the run: nothing can re-anchor it. Motion there is
    unobservable, so instead of integrating it, propagate the last VERIFIED motion at constant
    velocity (pre-gap scale); orientation held."""
    fps = 1.0 / np.median(np.diff(seq.timestamps))
    w = max(3, int(round(1.0 * fps)))
    v = (P[g0 - 1] - P[g0 - 1 - w]) / (seq.timestamps[g0 - 1] - seq.timestamps[g0 - 1 - w])
    P2, R2 = P.copy(), Rw.copy()
    for k in range(g0, N):
        P2[k] = P[g0 - 1] + v * (seq.timestamps[k] - seq.timestamps[g0 - 1])
        R2[k] = Rw[g0 - 1]
    out = RESULTS / a.seq / a.name / a.run
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    src = RESULTS / a.seq / a.src / a.run
    shutil.copy(src / "frame_stats.csv", out / "frame_stats.csv")
    with (out / "trajectory_final.txt").open("w") as h:
        h.write("# timestamp tx ty tz qx qy qz qw\n")
        for t, p_, r_ in zip(seq.timestamps, P2, R2):
            qq = Rot.from_matrix(r_).as_quat()
            h.write(f"{t:.9f} " + " ".join(f"{x:.9f}" for x in p_) + " " + " ".join(f"{x:.9f}" for x in qq) + "\n")
    meta = json.loads((src / "run_meta.json").read_text())
    meta.update(method=a.name, base=str(src), reanchor="tail-constant-velocity", tail_from=int(g0))
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"tail interval {g0}..{N-1}: constant-velocity propagation -> {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="SmokeRoom_s2")
    ap.add_argument("--src", default="droid")
    ap.add_argument("--run", default="run_01")
    ap.add_argument("--name", default="droid_gap")
    ap.add_argument("--vis-quantile", type=float, default=0.25, help="(ablation) V from the lowest-visibility quantile")
    ap.add_argument("--gap", default="geo", choices=["geo", "quantile"],
                    help="geo: V = longest interval where two-view geometry cannot be verified")
    ap.add_argument("--min-inliers", type=int, default=30, help="same criterion as cross-gap place verification")
    ap.add_argument("--merge-s", type=float, default=2.0, help="merge unverifiable runs separated by < this (s)")
    a = ap.parse_args()
    seq = SeqInput.load(a.seq)
    N = len(seq.timestamps)
    lab = seq.labels()
    vis = np.convolve(lab["dcp_transmission"].values, np.ones(13) / 13, mode="same")
    tt, xyz, q = read_tum(RESULTS / a.seq / a.src / a.run / "trajectory_final.txt")
    idx = {round(t, 4): k for k, t in enumerate(tt)}
    sel = np.array([idx.get(round(t, 4), -1) for t in seq.timestamps])
    assert (sel >= 0).all(), "expects a complete trajectory (DROID)"
    P, Q = xyz[sel], q[sel]                           # camera-to-world, DROID frame
    Rw = Rot.from_quat(Q).as_matrix()

    # 1. unobserved interval V
    if a.gap == "quantile":
        low = vis < np.quantile(vis, a.vis_quantile)
    else:
        ver = np.load(seq.root / "verifiability.npy")
        low = ver < a.min_inliers
        # merge unverifiable runs separated by short verifiable flickers
        fps = 1.0 / np.median(np.diff(seq.timestamps))
        gapk = int(round(a.merge_s * fps))
        idxs = np.flatnonzero(low)
        if len(idxs):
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
        return write_passthrough(a, seq, "no unobserved interval")
    g0, g1 = max(runs, key=lambda r: r[1] - r[0])
    if (seq.timestamps[g1] - seq.timestamps[g0]) < 2.0 or g0 < 10:
        return write_passthrough(a, seq, f"no unobserved interval >= 2 s (longest {g0}..{g1})")
    if g1 >= N - 10:
        return write_tail(a, seq, P, Rw, g0, N)
    print(f"unobserved interval V ({a.gap}): frames {g0}..{g1} ({(seq.timestamps[g1]-seq.timestamps[g0]):.0f}s)", flush=True)

    # 2. cross-gap place recognition
    dev = "cuda"
    sp = load_superpoint_from_onnx(SuperPoint(max_num_keypoints=1024), ONNX).to(dev).eval()
    lg = LightGlue(features="superpoint").to(dev).eval()
    c = seq.calib
    K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])
    cache = {}

    def feat(i):
        if i not in cache:
            g = torch.from_numpy(cv2.imread(seq.images[i], 0)).float().div(255)[None, None].to(dev)
            with torch.no_grad():
                cache[i] = sp({"image": g})
        return cache[i]
    pre = list(range(0, g0, 6))
    post = list(range(g1 + 1, N, 6))
    # cheap global retrieval: mean descriptor cosine, then verify top-3
    gdesc = {i: torch.nn.functional.normalize(feat(i)["descriptors"][0].mean(0), dim=0) for i in pre + post}
    G_pre = torch.stack([gdesc[i] for i in pre])
    pairs = []
    for i in post:
        sims = (G_pre @ gdesc[i]).cpu().numpy()
        for j in [pre[k] for k in np.argsort(-sims)[:3]]:
            fa, fb = feat(j), feat(i)
            with torch.no_grad():
                m = lg({"image0": {**fa, "image_size": torch.tensor([[640, 392]], device=dev)},
                        "image1": {**fb, "image_size": torch.tensor([[640, 392]], device=dev)}})["matches"][0].cpu().numpy()
            if len(m) < 40:
                continue
            p0 = fa["keypoints"][0].cpu().numpy()[m[:, 0]].astype(np.float64)
            p1 = fb["keypoints"][0].cpu().numpy()[m[:, 1]].astype(np.float64)
            E, mask = cv2.findEssentialMat(p0, p1, K, cv2.RANSAC, 0.999, 1.0)
            if E is None or E.shape != (3, 3) or mask.sum() < 40:
                continue
            _, Rr, tr, mk = cv2.recoverPose(E, p0, p1, K, mask=mask)
            if mk.sum() < 30:
                continue
            pairs.append((j, i, Rr, tr.ravel(), int(mk.sum())))   # x_i = Rr x_j + t  (cam j -> cam i)
    print(f"verified cross-gap pairs: {len(pairs)}", flush=True)
    if len(pairs) < 3:
        return write_passthrough(a, seq, f"only {len(pairs)} cross-gap place matches")

    # 3-4. Sim(3) for frames after cut c; choose c in V by robust residual
    J = np.array([p[0] for p in pairs]); I = np.array([p[1] for p in pairs])
    RR = np.stack([p[2] for p in pairs]); TR = np.stack([p[3] / np.linalg.norm(p[3]) for p in pairs])

    def fit(cut):
        m = I > cut
        if m.sum() < 3:
            return None
        j, i, Rr, tr = J[m], I[m], RR[m], TR[m]
        Rj, pj, Rwi, Pi = Rw[j], P[j], Rw[i], P[i]

        def res(x):
            s = np.exp(x[0]); Rs = Rot.from_rotvec(x[1:4]).as_matrix(); ts = x[4:7]
            Ri = Rs[None] @ Rwi                                   # post cameras in pre frame
            pi = s * (Pi @ Rs.T) + ts
            R_rel = np.transpose(Ri, (0, 2, 1)) @ Rj              # cam j -> cam i
            rr = Rot.from_matrix(np.transpose(Rr, (0, 2, 1)) @ R_rel).as_rotvec() * 2.0
            d = np.einsum("nji,nj->ni", Ri, pj - pi)              # Ri^T (pj - pi)
            t_pred = -d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-9)
            rt = np.cross(t_pred, tr)
            return np.c_[rr, rt].ravel()
        # multi-start: closed-form init (camera i stands near camera j) + scale grid; lowest cost wins
        from evaluate import umeyama
        c0, R0, t0 = umeyama(Pi, pj)
        lb = np.r_[np.log(1e-2), -np.inf * np.ones(6)]
        ub = np.r_[np.log(1e2), np.inf * np.ones(6)]
        best = None
        for sc in [1.0, 0.5, 2.0, 0.25, 4.0]:
            cc = max(c0 * sc, 1e-2)
            tt0 = (pj - cc * Pi @ R0.T).mean(0)
            x0 = np.clip(np.r_[np.log(cc), Rot.from_matrix(R0).as_rotvec(), tt0], lb + 1e-6, ub - 1e-6)
            sol = least_squares(res, x0, loss="soft_l1", f_scale=0.05, max_nfev=400, bounds=(lb, ub))
            if best is None or sol.cost < best.cost:
                best = sol
        x = best.x
        return best, (np.exp(x[0]), Rot.from_rotvec(x[1:4]).as_matrix(), x[4:7]), int(m.sum())
    # the break lies somewhere inside the unobserved interval V: fit once with all cross-gap pairs
    sol, (s, Rs, ts), n = fit(g1)
    cut = g1
    # model selection: is there a break? compare 'no break' (identity) with the Sim3 break (BIC)
    m_all = I > g1
    def res_identity():
        j, i, Rr, tr = J[m_all], I[m_all], RR[m_all], TR[m_all]
        R_rel = np.transpose(Rw[i], (0, 2, 1)) @ Rw[j]
        rr = Rot.from_matrix(np.transpose(Rr, (0, 2, 1)) @ R_rel).as_rotvec() * 2.0
        d = np.einsum("nji,nj->ni", Rw[i], P[j] - P[i])
        t_pred = -d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-9)
        return np.c_[rr, np.cross(t_pred, tr)].ravel()
    r0 = res_identity()
    k = r0.size
    cost0 = float(np.sum(np.sqrt(1 + (r0 / 0.05) ** 2) - 1) * 0.05 ** 2)   # same soft-l1 cost
    bic0 = k * np.log(cost0 / k + 1e-12)
    bic1 = k * np.log(sol.cost / k + 1e-12) + 7 * np.log(k)
    print(f"break test: cost no-break={cost0 / n:.4f} vs Sim3={sol.cost / n:.4f}  dBIC={bic0 - bic1:.1f}", flush=True)
    if bic1 >= bic0:
        return write_passthrough(a, seq, f"no significant break (dBIC={bic0 - bic1:.1f})")
    from evaluate import umeyama as _um
    print(f"Sim3 across gap: scale={s:.3f} (closed-form init {_um(P[I], P[J])[0]:.3f}), pairs={n}, cost={sol.cost / n:.4f}", flush=True)

    # 5. apply: observed segments rigid (pre: identity, post: fitted Sim3). Inside the unobserved
    #    interval V there is no information: bridge with the minimal assumption (linear position,
    #    slerp rotation) from the last observed pre-gap pose to the first re-anchored post-gap pose.
    P2, R2 = P.copy(), Rw.copy()
    P2[g1 + 1:] = (s * (Rs @ P[g1 + 1:].T)).T + ts
    R2[g1 + 1:] = Rs[None] @ Rw[g1 + 1:]
    a0, a1 = g0 - 1, min(g1 + 1, N - 1)
    from scipy.spatial.transform import Slerp
    sl = Slerp([0, 1], Rot.from_matrix(np.stack([R2[a0], R2[a1]])))
    for k in range(g0, g1 + 1):
        al = (k - a0) / (a1 - a0)
        P2[k] = (1 - al) * P2[a0] + al * P2[a1]
        R2[k] = sl(al).as_matrix()
    out = RESULTS / a.seq / a.name / a.run
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    src = RESULTS / a.seq / a.src / a.run
    shutil.copy(src / "frame_stats.csv", out / "frame_stats.csv")
    with (out / "trajectory_final.txt").open("w") as h:
        h.write("# timestamp tx ty tz qx qy qz qw\n")
        for t, p_, r_ in zip(seq.timestamps, P2, R2):
            qq = Rot.from_matrix(r_).as_quat()
            h.write(f"{t:.9f} " + " ".join(f"{v:.9f}" for v in p_) + " " + " ".join(f"{v:.9f}" for v in qq) + "\n")
    meta = json.loads((src / "run_meta.json").read_text())
    meta.update(method=a.name, status="completed", base=str(src), gap_blend=[int(g0), int(g1)], sim3_scale=float(s),
                cross_gap_pairs=len(pairs), visibility_interval=[int(g0), int(g1)])
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
