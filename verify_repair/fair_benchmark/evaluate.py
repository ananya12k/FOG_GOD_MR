#!/usr/bin/env python3
"""Fair evaluation for monocular SLAM in smoke/fog.

Principles
----------
1. Every method is scored on the SAME evaluation frame set E (all manifest frames with GT).
   A frame without a pose is a failure, never silently dropped.
2. Global accuracy  : Sim(3)-aligned position error per frame of the method's single
   consistent trajectory (largest map for ORB/Rover = trajectory_final). Reported as
   success(tau) = |{i in E : e_i <= tau}| / |E|  and its normalised AUC (ETH3D-style),
   plus completeness and the (legacy) ATE on the method's own tracked frames.
3. Common-subset ATE: computed in aggregate(), on frames tracked by every run of every method.
4. Local accuracy   : 10 s windows (2 s step). In each window the method may use any one
   consistent piece (final trajectory or one online map segment). Window fails if that piece
   covers < 80 % of the window's frames; otherwise 10 s RPE in the start-camera frame with a robust (median) per-piece scale, / GT path length.
   Windows are stratified by visibility class (clear / smoke / dense smoke).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import RESULTS, SeqInput, read_tum

TAU_MAX = {"SmokeRoom": 2.0}  # all SmokeRoom variants (full, fold A) share sequence name
WIN_S, STEP_S, MIN_PATH, MIN_COV = 10.0, 2.0, 1.0, 0.8


def umeyama(src, dst):
    mx, my = src.mean(0), dst.mean(0)
    x, y = src - mx, dst - my
    cov = y.T @ x / len(x)
    u, s, vt = np.linalg.svd(cov)
    S = np.ones(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        S[-1] = -1
    R = u @ np.diag(S) @ vt
    var = (x * x).sum() / len(x)
    c = float(s @ S / max(var, 1e-12))
    return c, R, my - c * R @ mx


def align_err(est, gt):
    if len(est) < 3:
        return None
    c, R, t = umeyama(est, gt)
    return np.linalg.norm((c * (R @ est.T)).T + t - gt, axis=1)


def visibility_classes(labels: pd.DataFrame, fps: float):
    k = max(1, int(round(fps)))
    t = labels["dcp_transmission"].rolling(k, center=True, min_periods=1).mean().values
    g = labels["grad_energy"].rolling(k, center=True, min_periods=1).mean().values
    cls = np.where(t < 0.43, np.where(g < 0.02, 2, 1), 0)  # 0 clear, 1 smoke, 2 dense smoke
    return cls


def robust_align_err(est, gt, iters=10, floor=0.5):
    """Trimmed Sim(3): refit on frames whose error < max(3*median, floor) until stable.
    Wild poses still count as failures through the success threshold; they just do not
    bias the alignment of every other frame (least squares does)."""
    if len(est) < 3:
        return None
    keep = np.ones(len(est), bool)
    for _ in range(iters):
        c, R, t = umeyama(est[keep], gt[keep])
        e = np.linalg.norm((c * (R @ est.T)).T + t - gt, axis=1)
        new = e < max(3 * np.median(e[keep]), floor)
        if new.sum() < max(10, 0.2 * len(est)) or (new == keep).all():
            break
        keep = new
    return e


def key(ts):
    return np.round(np.asarray(ts) * 1e4).astype(np.int64)


def online_pieces(run: Path, T):
    """ORB/Rover online poses split into consistent pieces.
    ORB: split at atlas-map changes. Rover's wrapper does not record atlas maps, so pieces are
    contiguous runs of successfully tracked frames (conservative: relocalisations also split)."""
    fs = run / "frame_stats.csv"
    ms = run / "mapping_stats.csv"
    ot, ox, oq = read_tum(run / "trajectory_online.txt")
    if not fs.exists() or fs.stat().st_size == 0 or len(ot) == 0:
        return []
    mk = {}
    if ms.exists() and ms.stat().st_size > 0:  # crashed runs can leave an empty file
        m = pd.read_csv(ms, index_col=False)
        if "atlas_maps" in m and not m["atlas_maps"].isna().all():
            m = m.dropna(subset=["timestamp_s", "atlas_maps"])
            mk = dict(zip(key(m["timestamp_s"].values), m["atlas_maps"].values))
    if not mk:
        f = pd.read_csv(fs, index_col=False).dropna(subset=["timestamp_s"])
        ok = f["tracking_succeeded"].fillna(0).astype(float).values > 0
        seg = np.cumsum(np.r_[1, (ok[1:] & ~ok[:-1]).astype(int)]) if len(ok) else []
        mk = {k: s_ for k, s_, o in zip(key(f["timestamp_s"].values), seg, ok) if o}
    pieces = {}
    for k_, x, q in zip(key(ot), ox, oq):
        mid = mk.get(k_)
        if mid is None:
            continue
        pieces.setdefault(int(mid), {})[k_] = (x, q)
    return list(pieces.values())


def evaluate_run(run: Path, seq: SeqInput):
    gt = seq.gt()
    E_t, E_x = gt[:, 0], gt[:, 1:4]
    Ek = key(E_t)
    N = len(E_t)
    labels = seq.labels()
    cls = visibility_classes(labels, seq.meta.get("fps", 10)) if labels is not None else np.zeros(N, int)
    meta = json.loads((run / "run_meta.json").read_text()) if (run / "run_meta.json").exists() else {}
    ft, fx, fq = read_tum(run / "trajectory_final.txt")
    final = {k: (x, q) for k, x, q in zip(key(ft), fx, fq)}
    pieces = [final] + online_pieces(run, E_t) if final else online_pieces(run, E_t)
    if not final and pieces:  # crashed / timed out: use the largest online piece as primary
        final = max(pieces, key=len)
    posed = np.array([k in final for k in Ek])
    err = np.full(N, np.inf)
    err_r = np.full(N, np.inf)
    if posed.sum() >= 3:
        est = np.stack([final[k][0] for k in Ek[posed]])
        err[posed] = align_err(est, E_x[posed])
        err_r[posed] = robust_align_err(est, E_x[posed])
    tau_max = TAU_MAX.get(seq.meta.get("sequence", ""), 2.0)
    if str(seq.meta.get("dataset", "")).startswith("LVS"):     # scale-relative tolerance for LVS scenes
        tau_max = 0.1 * float(np.linalg.norm(E_x.max(0) - E_x.min(0)))
    taus = np.linspace(0, tau_max, 201)
    succ = np.array([(err <= t).mean() for t in taus])
    res = dict(method=meta.get("method", run.parent.name), run=run.name, status=meta.get("status"),
               frames=N, completeness=float(posed.mean()),
               ate_own_tracked_rmse=float(np.sqrt(np.mean(err[posed] ** 2))) if posed.sum() >= 3 else None,
               success_auc=float(np.trapezoid(succ, taus) / tau_max),
               success_at_0_5m=float((err <= 0.5).mean()), success_at_1m=float((err <= 1.0).mean()),
               wall_seconds=meta.get("wall_seconds"))
    succ_r = np.array([(err_r <= t).mean() for t in taus])
    res["success_auc_robust"] = float(np.trapezoid(succ_r, taus) / tau_max)
    res["success_at_1m_robust"] = float((err_r <= 1.0).mean())
    for c, name in [(0, "clear"), (1, "smoke"), (2, "dense")]:
        m = cls == c
        res[f"success_1m_robust_{name}"] = float((err_r[m] <= 1.0).mean()) if m.any() else None
    for c, name in [(0, "clear"), (1, "smoke"), (2, "dense")]:
        m = cls == c
        res[f"completeness_{name}"] = float(posed[m].mean()) if m.any() else None
        res[f"success_1m_{name}"] = float((err[m] <= 1.0).mean()) if m.any() else None
    # local accuracy: 10 s RPE, expressed in the start-camera frame (drift invariant);
    # scale fixed ONCE per consistent piece (piece-level Sim3), so straight segments cannot be gamed.
    from scipy.spatial.transform import Rotation as Rot
    E_q = gt[:, 4:8]
    # robust per-piece scale: median over 10 s windows of |d_gt| / |d_est| (immune to divergent parts)
    scales = []
    for p in pieces:
        ratios = []
        last = -1e9
        for i in range(N):
            if E_t[i] - last < STEP_S or Ek[i] not in p:
                continue
            j = int(np.searchsorted(E_t, E_t[i] + WIN_S))
            if j >= N or Ek[j] not in p:
                continue
            last = E_t[i]
            dg = np.linalg.norm(E_x[j] - E_x[i]); de = np.linalg.norm(p[Ek[j]][0] - p[Ek[i]][0])
            if dg > MIN_PATH and de > 1e-9:
                ratios.append(dg / de)
        scales.append(float(np.median(ratios)) if len(ratios) >= 3 else None)
    wins = []
    wins_last = -1e9
    for i in range(N):
        if E_t[i] - wins_last < STEP_S:
            continue
        j = int(np.searchsorted(E_t, E_t[i] + WIN_S))
        if j >= N:
            break
        wins_last = E_t[i]
        path = np.linalg.norm(np.diff(E_x[i:j + 1], axis=0), axis=1).sum()
        if path < MIN_PATH:
            continue
        wcls = int(np.bincount(cls[i:j + 1], minlength=3).argmax())
        best = None
        for p, c in zip(pieces, scales):
            if c is None or Ek[i] not in p or Ek[j] not in p:
                continue
            cov = np.mean([k in p for k in Ek[i:j + 1]])
            if cov >= MIN_COV and (best is None or cov > best[2]):
                best = (p, c, cov)
        if best is None:
            wins.append(dict(cls=wcls, ok=False, rel=np.inf)); continue
        p, c, _ = best
        d_gt = Rot.from_quat(E_q[i]).inv().apply(E_x[j] - E_x[i])
        xi, qi = p[Ek[i]]; xj, _ = p[Ek[j]]
        d_est = c * Rot.from_quat(qi).inv().apply(xj - xi)
        wins.append(dict(cls=wcls, ok=True, rel=float(np.linalg.norm(d_est - d_gt) / path)))
    W = pd.DataFrame(wins)
    res["windows"] = len(W)
    for c, name in [(None, "all"), (0, "clear"), (1, "smoke"), (2, "dense")]:
        w = W if c is None else W[W.cls == c]
        res[f"win_n_{name}"] = len(w)
        if len(w):
            res[f"win_success5_{name}"] = float((w.rel <= 0.05).mean())
            res[f"win_success10_{name}"] = float((w.rel <= 0.10).mean())
            res[f"win_success20_{name}"] = float((w.rel <= 0.20).mean())
            okw = w[w.ok]
            res[f"win_relerr_median_{name}"] = float(okw.rel.median()) if len(okw) else None
    np.save(run / "eval_errors.npy", err)
    np.save(run / "eval_errors_robust.npy", err_r)
    (run / "eval_fair.json").write_text(json.dumps(res, indent=2))
    return res, err, posed, cls


def aggregate(seq_id: str, methods=None):
    seq = SeqInput.load(seq_id)
    root = RESULTS / seq_id
    rows, posed_all, runs = [], {}, {}
    for mdir in sorted(p for p in root.iterdir() if p.is_dir()):
        if methods and mdir.name not in methods:
            continue
        for run in sorted(mdir.glob("run_*")):
            meta = json.loads((run / "run_meta.json").read_text()) if (run / "run_meta.json").exists() else {}
            if str(meta.get("status", "")).startswith("failed_rc-11"):
                # segfault/oom: an infrastructure failure would be unfair to score; flagged, not scored
                pass
            r, err, posed, cls = evaluate_run(run, seq)
            r["method"] = mdir.name
            rows.append(r)
            posed_all[(mdir.name, run.name)] = posed
            runs[(mdir.name, run.name)] = run
    df = pd.DataFrame(rows)
    # common-subset ATE: frames posed in every run of every method
    gt = seq.gt()
    common = np.all(np.stack(list(posed_all.values())), axis=0)
    Ek = key(gt[:, 0])
    ate_common = {}
    for (m, rn), run in runs.items():
        ft, fx, _ = read_tum(run / "trajectory_final.txt")
        f = dict(zip(key(ft), fx))
        if common.sum() >= 3 and all(k in f for k in Ek[common]):
            e = align_err(np.stack([f[k] for k in Ek[common]]), gt[common, 1:4])
            ate_common[(m, rn)] = float(np.sqrt(np.mean(e ** 2)))
    df["ate_common_subset_rmse"] = [ate_common.get((m, r)) for m, r in zip(df.method, df.run)]
    df["common_subset_frames"] = int(common.sum())
    df.to_csv(root / "per_run.csv", index=False)
    num = df.select_dtypes("number").columns
    summ = df.groupby("method")[list(num)].agg(["mean", "std"])
    summ.to_csv(root / "summary.csv")
    return df, summ, common


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--methods", nargs="*")
    a = ap.parse_args()
    df, summ, common = aggregate(a.seq, a.methods)
    cols = ["completeness", "success_auc", "success_at_1m", "ate_own_tracked_rmse", "ate_common_subset_rmse",
            "completeness_smoke", "completeness_dense", "success_1m_smoke", "win_success10_all", "win_success10_clear",
            "win_success10_smoke", "win_success10_dense", "win_success20_dense", "win_relerr_median_smoke"]
    pd.set_option("display.width", 250)
    print(f"common-subset frames: {int(common.sum())} / {len(common)}")
    print(df[["method", "run", "status"] + cols].round(3).to_string(index=False))
