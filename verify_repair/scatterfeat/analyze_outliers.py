#!/usr/bin/env python3
"""Hypothesis test: in smoke, wrong matches are STRUCTURED (geometrically coherent), not random.

On real SmokeRoom pairs (TRAIN fold, source >= 7200, diagnostic only), per visibility class:
  coherence   = fraction of wrong matches (>4 px from GT epipolar line) explained by their OWN best
                fundamental matrix (RANSAC, 1 px), vs. a null where the same wrong matches are
                re-paired at random (random outliers with the same spatial statistics).
  silent fail = fraction of pairs where RANSAC on ALL matches returns a model whose inliers are
                mostly wrong matches (i.e. the estimator locked onto the medium).
"""
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, "/scratch/hanvitha/SLAM_Benchmark/fair_benchmark")
from common import SeqInput  # noqa: E402
from evaluate import visibility_classes  # noqa: E402
from eval_pairs import Learned, pose, epi_dist  # noqa: E402


def consensus(p0, p1):
    if len(p0) < 8:
        return np.nan, None
    F, m = cv2.findFundamentalMat(p0, p1, cv2.FM_RANSAC, 1.0, 0.999)
    if F is None or m is None:
        return 0.0, None
    return float(m.mean()), m.ravel().astype(bool)


def main():
    seq = SeqInput.load("SmokeRoom_s1")
    gt = seq.gt()
    lab = seq.labels()
    src = lab.source_index.values
    cls = visibility_classes(lab, seq.meta["fps"])
    c = seq.calib
    K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])
    rng = np.random.default_rng(0)
    for pre in (None, "sin"):
        m = Learned("superpoint", pre=pre)
        for cl, name in [(0, "clear"), (1, "haze"), (2, "dense")]:
            idx = [i for i in range(len(src) - 10) if src[i] >= 7200 and cls[i] == cl]
            if not idx:
                continue
            coh, null, silent, nwrong = [], [], [], []
            for i in rng.choice(idx, min(80, len(idx)), replace=False):
                j = i + 10
                T = np.linalg.inv(pose(gt[j])) @ pose(gt[i])
                if np.linalg.norm(T[:3, 3]) < 0.1:
                    continue
                p0, p1 = m.match(cv2.imread(seq.images[i]), cv2.imread(seq.images[j]))
                p0, p1 = np.float64(p0), np.float64(p1)
                if len(p0) < 12:
                    continue
                ed = epi_dist(p0, p1, K, T)
                wrong = ed > 4
                nwrong.append(wrong.mean())
                if wrong.sum() >= 12:
                    coh.append(consensus(p0[wrong], p1[wrong])[0])
                    perm = rng.permutation(wrong.sum())
                    null.append(consensus(p0[wrong], p1[wrong][perm])[0])
                _, inl = consensus(p0, p1)
                if inl is not None and inl.sum() >= 8:
                    silent.append(float(wrong[inl].mean() > 0.5))
            print(f"{'SuperPoint' + ('+SIN' if pre else ''):15s} {name:5s} pairs={len(silent):3d} "
                  f"wrong-frac={np.mean(nwrong):.2f}  coherence(wrong)={np.nanmean(coh):.2f} "
                  f"vs random-null={np.nanmean(null):.2f}  RANSAC-locked-on-medium={np.mean(silent):.2f}", flush=True)


if __name__ == "__main__":
    main()
