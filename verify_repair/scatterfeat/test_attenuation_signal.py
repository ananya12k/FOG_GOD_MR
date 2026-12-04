#!/usr/bin/env python3
"""Premise test: is the scattering medium a usable depth-change (scale) signal on REAL smoke?

For the same scene point seen in frames i and j:  -ln(C_j / C_i) = beta * (d_j - d_i)
(C = local contrast of the point, which is proportional to transmission; the intrinsic contrast cancels).
Depths d_i, d_j come from triangulation with GT poses (metric). Contrast = local std of a 9x9 patch,
noise-corrected. Fit beta and correlation per visibility class. Clear air is the control (expect beta ~ 0).
TRAIN fold only (source frames >= 7200); diagnostic.
"""
import sys

import cv2
import numpy as np

sys.path.insert(0, "/scratch/hanvitha/SLAM_Benchmark/fair_benchmark")
from common import SeqInput  # noqa: E402
from evaluate import visibility_classes  # noqa: E402
from eval_pairs import Learned, pose, epi_dist  # noqa: E402


def contrast(gray, pts, r=4):
    out = []
    H, W = gray.shape
    for x, y in pts.astype(int):
        if r <= x < W - r and r <= y < H - r:
            out.append(gray[y - r:y + r + 1, x - r:x + r + 1].std())
        else:
            out.append(np.nan)
    return np.array(out)


def noise_sigma(gray):
    hp = gray - cv2.GaussianBlur(gray, (0, 0), 1.0)
    return 1.4826 * np.median(np.abs(hp - np.median(hp)))


def main():
    seq = SeqInput.load("SmokeRoom_s1")
    gt = seq.gt()
    lab = seq.labels()
    src = lab.source_index.values
    cls = visibility_classes(lab, seq.meta["fps"])
    c = seq.calib
    K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])
    m = Learned("superpoint", pre="sin")          # more matches in smoke; geometry checked with GT
    rng = np.random.default_rng(0)
    for cl, name in [(0, "clear"), (1, "haze/smoke"), (2, "dense")]:
        idx = [i for i in range(len(src) - 24) if src[i] >= 7200 and cls[i] == cl]
        X, Y = [], []
        for i in rng.choice(idx, min(60, len(idx)), replace=False):
            j = i + 24                               # ~1 s at 24.5 Hz: depth changes ~0.5 m
            Ti, Tj = pose(gt[i]), pose(gt[j])
            T = np.linalg.inv(Tj) @ Ti
            if np.linalg.norm(T[:3, 3]) < 0.2:
                continue
            A, B = cv2.imread(seq.images[i]), cv2.imread(seq.images[j])
            p0, p1 = m.match(A, B)
            p0, p1 = np.float64(p0), np.float64(p1)
            if len(p0) < 10:
                continue
            ok = epi_dist(p0, p1, K, T) < 1.5          # geometrically verified scene correspondences
            p0, p1 = p0[ok], p1[ok]
            if len(p0) < 5:
                continue
            P0 = K @ np.eye(3, 4)
            P1 = K @ T[:3]
            Xh = cv2.triangulatePoints(P0, P1, p0.T, p1.T)
            Xc = (Xh[:3] / Xh[3]).T                    # in camera i
            di = Xc[:, 2]
            dj = (T[:3, :3] @ Xc.T + T[:3, 3:4]).T[:, 2]
            ga = cv2.cvtColor(A, cv2.COLOR_BGR2GRAY).astype(np.float32)
            gb = cv2.cvtColor(B, cv2.COLOR_BGR2GRAY).astype(np.float32)
            na, nb = noise_sigma(ga), noise_sigma(gb)
            ca = np.sqrt(np.maximum(contrast(ga, p0) ** 2 - na ** 2, 1e-6))
            cb = np.sqrt(np.maximum(contrast(gb, p1) ** 2 - nb ** 2, 1e-6))
            good = (di > 0.3) & (dj > 0.3) & (di < 25) & (dj < 25) & np.isfinite(ca) & np.isfinite(cb) & (ca > 2) & (cb > 2)
            X += list((dj - di)[good])
            Y += list((-np.log(cb / ca))[good])
        X, Y = np.array(X), np.array(Y)
        if len(X) < 20:
            print(name, "too few points")
            continue
        beta = float((X * Y).sum() / (X * X).sum())     # line through origin
        r = float(np.corrcoef(X, Y)[0, 1])
        # robust: binned medians
        bins = np.quantile(X, np.linspace(0, 1, 6))
        med = [float(np.median(Y[(X >= a) & (X < b)])) for a, b in zip(bins[:-1], bins[1:])]
        print(f"{name:10s} n={len(X):5d}  beta={beta:+.3f} /m   corr={r:+.3f}   "
              f"median -ln(C2/C1) per depth-change quintile: {[round(v, 3) for v in med]}  "
              f"(quintile edges m: {[round(v, 2) for v in bins]})", flush=True)


if __name__ == "__main__":
    main()
