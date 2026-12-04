#!/usr/bin/env python3
"""Merge several match caches (tri_matches*.npz) of one sequence into tri_matches_<tag>.npz.

Keypoints of different detectors / inputs are concatenated per frame; match indices are offset so the merged
cache has exactly the format of a single cache (kp_<k>, m_<k>_<d>), and every downstream module (verified
models, baseline-ratio triplets, crossing consistency, DP gate) runs unchanged. Triplets only ever link a
keypoint to itself within one source, because indices of different sources never coincide.
Usage: merge_caches.py <tag> <seq> <cache1.npz> <cache2.npz> ...   (cache names relative to inputs/<seq>/)
"""
import sys

import numpy as np

from common import SeqInput


def main(tag, seqid, names):
    seq = SeqInput.load(seqid)
    out = seq.root / f"tri_matches_{tag}.npz"
    if out.exists():
        print("exists", out); return
    zs = [np.load(seq.root / n) for n in names]
    N = len(seq.images)
    res = {}
    for k in range(N):
        kps = [z[f"kp_{k}"] if f"kp_{k}" in z else np.zeros((0, 2), np.float32) for z in zs]
        res[f"kp_{k}"] = np.concatenate(kps).astype(np.float32)
    off = {k: np.cumsum([0] + [len(z[f"kp_{k}"]) if f"kp_{k}" in z else 0 for z in zs])[:-1] for k in range(N)}
    for k in range(N):
        for d in range(1, 5):
            if k + d >= N:
                break
            ms = []
            for j, z in enumerate(zs):
                key = f"m_{k}_{d}"
                if key in z and len(z[key]):
                    m = z[key].astype(np.int64).copy()
                    m[:, 0] += off[k][j]; m[:, 1] += off[k + d][j]
                    ms.append(m)
            res[f"m_{k}_{d}"] = np.concatenate(ms).astype(np.int32) if ms else np.zeros((0, 2), np.int32)
    np.savez_compressed(out, **res)
    print("wrote", out, "sources", names)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
