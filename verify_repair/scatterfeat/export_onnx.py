#!/usr/bin/env python3
"""Export a ScatterPoint checkpoint to a Rover-SLAM-compatible ONNX (same I/O as the shipped
superpoint.onnx: image[1,1,H,W] in [0,1] -> keypoints int64[1,N,2] (x,y), scores[1,N],
descriptors[1,N,256]) and assemble a run directory: <out>/onnxmodel/{superpoint,lightglue_sim}.onnx
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import ScatterPoint

ONNX = "/scratch/hanvitha/SLAM_Benchmark/Rover-SLAM/onnxmodel/superpoint.onnx"
LG = "/scratch/hanvitha/SLAM_Benchmark/Rover-SLAM/onnxmodel/lightglue_sim.onnx"


class Wrapper(nn.Module):
    def __init__(self, net: ScatterPoint, rel_power=1.0, score_mode="det_rel", min_trust=0.0):
        super().__init__()
        self.net, self.rel_power = net, rel_power
        self.score_mode, self.min_trust = score_mode, min_trust

    def forward(self, image):
        d = self.net.dense(image)
        rel = d["rel"] ** self.rel_power if d["rel"] is not None else None
        # trust mode: keypoint LOCATIONS from the detector alone; exported SCORE = trust (reliability)
        s = self.net.heatmap(d["logits"], None if self.score_mode == "trust" else rel)   # (1,H,W)
        r = 4
        zeros = torch.zeros_like(s)
        mp = lambda x: F.max_pool2d(x[:, None], kernel_size=2 * r + 1, stride=1, padding=r)[:, 0]
        mask = s == mp(s)
        for _ in range(2):
            supp = mp(mask.float()) > 0
            ss = torch.where(supp, zeros, s)
            mask = mask | ((ss == mp(ss)) & (~supp))
        s = torch.where(mask, s, zeros)
        h, w = s.shape[-2:]
        border = torch.zeros_like(s, dtype=torch.bool)
        border[:, 4:h - 4, 4:w - 4] = True
        s = torch.where(border, s, zeros)
        idx = torch.nonzero(s[0] > 0.0005)                           # (N,2) (y,x)
        scores = s[0][idx[:, 0], idx[:, 1]]
        kp = torch.flip(idx, [1])                                    # (x,y) int64
        kpf = kp.float()
        if self.score_mode == "trust":
            H8, W8 = d["rel"].shape[-2:]
            gr = (kpf + 0.5) / torch.stack([torch.tensor(W8 * 8.0), torch.tensor(H8 * 8.0)]).to(kpf) * 2 - 1
            scores = F.grid_sample(d["rel"], gr[None, None], mode="bilinear", align_corners=False)[0, 0, 0]
            if self.min_trust > 0:                                   # trust-gated matching
                keep = scores >= self.min_trust
                kp, kpf, scores = kp[keep], kpf[keep], scores[keep]
        desc = d["desc"]
        b, c, hh, ww = desc.shape
        g = (kpf - 8 / 2 + 0.5) / torch.stack([torch.tensor(ww * 8 - 8 / 2 - 0.5), torch.tensor(hh * 8 - 8 / 2 - 0.5)]).to(kpf)
        g = g * 2 - 1
        de = F.grid_sample(desc, g[None, None], mode="bilinear", align_corners=True)[0, :, 0].t()
        de = F.normalize(de, p=2, dim=1)
        return kp[None], scores[None], de[None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", help="ScatterPoint checkpoint; omit to export the identity-initialised student")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rel-power", type=float, default=1.0)
    ap.add_argument("--sin-only", action="store_true", help="pretrained SuperPoint + SIN layer, no training")
    ap.add_argument("--score-mode", default="det_rel", choices=["det_rel", "trust"])
    ap.add_argument("--min-trust", type=float, default=0.0)
    ap.add_argument("--hw", type=int, nargs=2, default=[294, 480], help="Rover input size (H W) for this sequence")
    a = ap.parse_args()
    if a.ckpt:
        args = json.loads((Path(a.ckpt).parent / "args.json").read_text())
        net = ScatterPoint(ONNX, use_stem=not args["no_stem"], use_film=not args["no_film"], use_rel=not args["no_rel"], stem_version=args.get("stem_version", 2), use_sin=args.get("sin", False))
        net.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
    elif a.sin_only:
        net = ScatterPoint(ONNX, use_stem=False, use_film=False, use_rel=False, use_sin=True)
    else:
        net = ScatterPoint(ONNX)
    net.eval()
    W = Wrapper(net, a.rel_power, a.score_mode, a.min_trust).eval()
    out = Path(a.out)
    (out / "onnxmodel").mkdir(parents=True, exist_ok=True)
    f = out / "onnxmodel/superpoint.onnx"
    x = torch.rand(1, 1, *a.hw)
    torch.onnx.export(W, x, str(f), input_names=["image"], output_names=["keypoints", "scores", "descriptors"],
                      dynamic_axes={"keypoints": {1: "num_keypoints"},
                                    "scores": {1: "num_keypoints"}, "descriptors": {1: "num_keypoints"}},
                      opset_version=16, dynamo=False)
    lg = out / "onnxmodel/lightglue_sim.onnx"
    if not lg.exists():
        os.symlink(LG, lg)
    # parity check against PyTorch and (for the identity student) against the shipped SuperPoint ONNX
    import cv2
    img = cv2.imread("/scratch/hanvitha/SLAM_Benchmark/fair_benchmark/inputs/SmokeRoom_images/005500.png", 0)
    img = cv2.resize(img, (a.hw[1], a.hw[0]), interpolation=cv2.INTER_AREA).astype(np.float32)[None, None] / 255
    mine = ort.InferenceSession(str(f), providers=["CPUExecutionProvider"]).run(None, {"image": img})
    ref = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"]).run(None, {"image": img})
    print("exported", f, "kp", mine[0].shape, "desc", mine[2].shape, "| shipped SuperPoint kp", ref[0].shape)
    if mine[0].shape == ref[0].shape:
        print("max |kp diff|", np.abs(mine[0] - ref[0]).max(), "max |desc diff|", np.abs(mine[2] - ref[2]).max(),
              "max |score diff|", np.abs(mine[1] - ref[1]).max())


if __name__ == "__main__":
    main()
