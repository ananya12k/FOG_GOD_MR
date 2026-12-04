#!/usr/bin/env python3
"""Scale bridging across evidence-free gaps without a revisit, via a monocular metric-depth prior.

Where no verified baseline-ratio observation spans a run of steps (dense fog: nothing matches), the SLAM's
scale across the gap is unobservable from geometry. On each side we estimate c = log(metric depth / SLAM
depth) at triangulated keypoints (SLAM poses + verified matches; metric depth from Depth-Anything-V2).
The scale change across the gap is c_post - c_pre (a constant depth-model bias cancels in the difference).

Data-driven acceptance (no tuned threshold): the same estimator is run on ~15 pseudo-gaps placed where
verified ratio evidence IS available; its error against the verified answer gives sigma_depth for this
sequence (and selects the indoor or outdoor metric model, whichever is more consistent). A gap is corrected
only if |c_post - c_pre| > 3 sigma_depth. Steps from the gap on are rescaled by exp(c_post - c_pre).
No GT is used.
"""
import argparse
import json
import shutil

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot

from common import RESULTS, SeqInput, read_tum

MODELS = {"indoor": "depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf",
          "outdoor": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf"}
W = 8  # frames per side


class DepthNet:
    def __init__(self, name, dev="cuda"):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.proc = AutoImageProcessor.from_pretrained(MODELS[name])
        self.net = AutoModelForDepthEstimation.from_pretrained(MODELS[name]).to(dev).eval().half()
        self.dev, self.cache = dev, {}

    @torch.no_grad()
    def __call__(self, path):
        if path not in self.cache:
            im = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
            x = self.proc(images=im, return_tensors="pt")["pixel_values"].to(self.dev).half()
            d = self.net(pixel_values=x).predicted_depth
            d = torch.nn.functional.interpolate(d[:, None].float(), size=im.shape[:2], mode="bilinear")[0, 0]
            self.cache[path] = d.cpu().numpy()
        return self.cache[path]


def frame_logratio(seq, z, K, P, Rw, f, depth, dmax=2):
    """median log(metric / SLAM) depth over keypoints of frame f triangulated with frames f+1..f+dmax."""
    vals = []
    D = depth(seq.images[f])
    for d in range(1, dmax + 1):
        g = f + d
        if g >= len(P) or f"m_{f}_{d}" not in z:
            continue
        m = z[f"m_{f}_{d}"]
        if len(m) < 12:
            continue
        p0 = z[f"kp_{f}"][m[:, 0]].astype(np.float64); p1 = z[f"kp_{g}"][m[:, 1]].astype(np.float64)
        T = np.linalg.inv(np.r_[np.c_[Rw[g], P[g]], [[0, 0, 0, 1]]]) @ np.r_[np.c_[Rw[f], P[f]], [[0, 0, 0, 1]]]
        if np.linalg.norm(T[:3, 3]) < 1e-12:
            continue
        X = cv2.triangulatePoints(K @ np.eye(3, 4), K @ T[:3], p0.T, p1.T)
        X = (X[:3] / X[3]).T
        Xg = X @ T[:3, :3].T + T[:3, 3]
        c1 = -T[:3, :3].T @ T[:3, 3]
        cosang = (X * (X - c1)).sum(1) / (np.linalg.norm(X, axis=1) * np.linalg.norm(X - c1, axis=1) + 1e-12)
        ok = (X[:, 2] > 0) & (Xg[:, 2] > 0) & (np.degrees(np.arccos(np.clip(cosang, -1, 1))) > 1.0)
        if ok.sum() < 8:
            continue
        u = np.clip(p0[ok, 0].round().astype(int), 0, D.shape[1] - 1); v = np.clip(p0[ok, 1].round().astype(int), 0, D.shape[0] - 1)
        vals.append(np.log(np.maximum(D[v, u], 1e-3)) - np.log(X[ok, 2]))
    return float(np.median(np.concatenate(vals))) if vals else np.nan


def side(seq, z, K, P, Rw, frames, depth):
    v = [frame_logratio(seq, z, K, P, Rw, f, depth) for f in frames if 0 <= f < len(P) - 1]
    v = np.array([x for x in v if np.isfinite(x)])
    return (float(np.median(v)), len(v)) if len(v) >= 3 else (np.nan, len(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--src", default="droid")
    ap.add_argument("--run", default="run_01")
    ap.add_argument("--name", default="gapdepth")
    ap.add_argument("--ncal", type=int, default=15)
    a = ap.parse_args()
    seq = SeqInput.load(a.seq)
    src = RESULTS / a.seq / a.src / a.run
    tt, P, q = read_tum(src / "trajectory_final.txt")
    Rw = Rot.from_quat(q).as_matrix()
    N = len(P)
    c = seq.calib
    K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])
    z = np.load(seq.root / "tri_matches.npz")
    O = np.load(seq.root / "verified_ratios.npy")
    cover = np.zeros(N - 1, bool)
    for i, m in zip(O[:, 0].astype(int), O[:, 2].astype(int)):
        cover[i:m] = True
    gaps, st = [], None
    for k, cv in enumerate(np.r_[cover, True]):
        if not cv and st is None:
            st = k
        if cv and st is not None:
            gaps.append((st, k - 1)); st = None
    gaps = [(g0, g1) for g0, g1 in gaps if g0 >= W and g1 + W < N - 1]
    info = dict(gaps=[list(map(int, g)) for g in gaps], applied=[])
    Pn = P.copy()
    if gaps:
        # calibration pseudo-gaps: covered single steps, evenly spaced, away from real gaps
        ok_steps = [t for t in range(W, N - 1 - W) if cover[max(0, t - 2):t + 3].all()
                    and all(abs(t - g0) > 2 * W and abs(t - g1) > 2 * W for g0, g1 in gaps)]
        cal = ok_steps[:: max(1, len(ok_steps) // a.ncal)][: a.ncal]
        # verified answer at a pseudo-gap: median (o - slam ratio) over triplets spanning t (SLAM's own jump)
        n = lambda X, i, j: np.linalg.norm(X[j] - X[i], axis=1) + 1e-12
        i_, k_, m_ = O[:, 0].astype(int), O[:, 1].astype(int), O[:, 2].astype(int)
        resid = O[:, 3] - np.log(n(P, k_, m_) / n(P, i_, k_))
        best = None
        for name in MODELS:
            depth = DepthNet(name)
            errs = []
            for t in cal:
                pre, _ = side(seq, z, K, P, Rw, range(t - W, t), depth)
                post, _ = side(seq, z, K, P, Rw, range(t + 1, t + 1 + W), depth)
                sel = (i_ <= t) & (m_ > t)
                if np.isfinite(pre) and np.isfinite(post) and sel.sum() >= 3:
                    errs.append((post - pre) - np.median(resid[sel]))
            if len(errs) >= 5:
                sig = 1.4826 * np.median(np.abs(np.array(errs) - np.median(errs))) + 1e-3
                if best is None or sig < best[1]:
                    best = (name, sig, depth)
            del depth
            torch.cuda.empty_cache()
        if best is not None:
            name, sig, depth = best
            info.update(depth_model=name, sigma_depth=sig)
            lam = np.zeros(N - 1)
            for g0, g1 in gaps:
                pre, npre = side(seq, z, K, P, Rw, range(g0 - W, g0 + 1), depth)
                post, npost = side(seq, z, K, P, Rw, range(g1 + 1, g1 + 1 + W), depth)
                if not (np.isfinite(pre) and np.isfinite(post)):
                    continue
                dj = post - pre
                rec = dict(gap=[int(g0), int(g1)], jump=float(dj), z=float(abs(dj) / sig))
                if abs(dj) > 3 * sig:
                    lam[g0:] += dj
                    rec["applied"] = True
                info["applied"].append(rec)
            Pn = np.vstack([P[:1], P[0] + np.cumsum(np.diff(P, axis=0) * np.exp(lam)[:, None], axis=0)])
    out = RESULTS / a.seq / a.name / a.run
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for f in ("frame_stats.csv", "console.log"):
        if (src / f).exists():
            shutil.copy(src / f, out / f)
    with (out / "trajectory_final.txt").open("w") as h:
        for t_, x, qq in zip(tt, Pn, q):
            h.write(f"{t_:.9f} {x[0]:.9f} {x[1]:.9f} {x[2]:.9f} {qq[0]:.8f} {qq[1]:.8f} {qq[2]:.8f} {qq[3]:.8f}\n")
    meta = json.loads((src / "run_meta.json").read_text())
    meta.update(method=a.name, base=str(src), gap_depth=info)
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print(a.seq, a.run, json.dumps({k: v for k, v in info.items() if k != "gaps"})[:300])


if __name__ == "__main__":
    main()
