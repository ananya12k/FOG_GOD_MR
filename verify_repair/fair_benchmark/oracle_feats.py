#!/usr/bin/env python3
"""DIAGNOSIS ONLY (uses the clear rendering = privileged information): where does fog hurt ALIKED evidence?
LVS renders each trajectory at 4 fog levels, pixel-aligned. For a fogged sequence we build ALIKED+LightGlue
match caches with keypoints (K) and descriptors (D) taken from either the fog (f) or the clear (c) frame:
  KfDc : fog keypoints, clear descriptors   -> how much a fog-robust DESCRIPTOR could gain
  KcDf : clear keypoints, fog descriptors   -> how much a fog-robust DETECTOR could gain
(KfDf = tri_matches_aliked.npz; KcDc = the clear sequence.) Output inputs/<seq>/tri_matches_aliked_or<mode>.npz
Usage: oracle_feats.py <mode: KfDc|KcDf> <fog seq> ...
"""
import sys

import cv2
import numpy as np
import torch

from common import SeqInput
from lightglue import ALIKED, LightGlue
from lightglue.utils import ImagePreprocessor

DMAX = 4


@torch.no_grad()
def main(mode, sid):
    seq = SeqInput.load(sid)
    clear = SeqInput.load(sid.rsplit("_", 1)[0] + "_none")
    assert len(clear.images) == len(seq.images)
    out_p = seq.root / f"tri_matches_aliked_or{mode}.npz"
    dev = "cuda"
    ex = ALIKED(max_num_keypoints=2048, detection_threshold=0.0).to(dev).eval()
    lg = LightGlue(features="aliked").to(dev).eval()
    c = seq.calib
    K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])
    N = len(seq.images)
    feats, out = {}, {}

    def dense(path):
        g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        img = torch.from_numpy(cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)).permute(2, 0, 1).float().div(255)[None].to(dev)
        img, scales = ImagePreprocessor(**ex.preprocess_conf)(img)
        fm, sm = ex.extract_dense_map(img)
        return fm, sm, scales, img.shape, g.shape

    def feat(k):
        if k not in feats:
            fF, sF, scales, ish, gsh = dense(seq.images[k])
            fC, sC, _, _, _ = dense(clear.images[k])
            sm = sF if mode[1] == "f" else sC
            fm = fF if mode[3] == "f" else fC
            kpn, ksc, _ = ex.dkd(sm, image_size=None)
            desc, _ = ex.desc_head(fm, kpn)
            h, w = ish[-2:]
            wh = torch.tensor([w - 1, h - 1], device=dev)
            kp = ex.scale_keypoints(wh * (torch.stack(kpn) + 1) / 2.0 + ex.coords_offset, scales)
            f = {"keypoints": kp, "descriptors": torch.stack(desc),
                 "image_size": torch.tensor([[gsh[1], gsh[0]]], device=dev).float()}
            feats[k] = f
            out[f"kp_{k}"] = kp[0].cpu().numpy().astype(np.float32)
        return feats[k]

    for k in range(N):
        fk = feat(k)
        for d in range(1, DMAX + 1):
            if k + d >= N:
                break
            fj = feat(k + d)
            m = lg({"image0": fk, "image1": fj})["matches"][0].cpu().numpy()
            keep = np.zeros((0, 2), np.int32)
            if len(m) >= 8:
                p0 = out[f"kp_{k}"][m[:, 0]].astype(np.float64)
                p1 = out[f"kp_{k + d}"][m[:, 1]].astype(np.float64)
                E, mask = cv2.findEssentialMat(p0, p1, K, cv2.RANSAC, 0.999, 1.0)
                if E is not None and mask is not None:
                    keep = m[mask.ravel() > 0].astype(np.int32)
            out[f"m_{k}_{d}"] = keep
        feats.pop(k - 1, None)
    np.savez_compressed(out_p, **out)
    print("wrote", out_p, N)


if __name__ == "__main__":
    for s in sys.argv[2:]:
        main(sys.argv[1], s)
