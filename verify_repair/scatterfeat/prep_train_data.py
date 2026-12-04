#!/usr/bin/env python3
"""Build the training pool: rectified clear frames from NON-TEST sequences + monocular depth.

SmokeRoom (real-smoke test) and the LVS fog dataset are never used for training.
Depth comes from Depth-Anything-V2-Small (relative). It is only used to make the
synthetic scattering depth-dependent (t = exp(-beta * d)), so relative depth suffices.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, "/scratch/hanvitha/SLAM_Benchmark/fair_benchmark")
from common import BENCH, load_yaml, mei_to_pinhole_maps  # noqa: E402

OUT = BENCH / "scatterfeat/data/train_pool"
TRAIN_SEQS = ["Long_Corridor", "Multi_Floor", "BlockLiDAR", "BlockVisual", "FlashLight", "OutdoorNight", "Endofworld"]
PER_SEQ = 1100


def frames_of(seq):
    base = BENCH / seq
    if seq == "Endofworld":
        d = base / "data/visual_endofworld/image_lcam_front"
        return sorted(d.glob("*.png")), None, None
    d = next((base / "data").glob("*/cam_0"))
    files = sorted(d.glob("*.png"), key=lambda p: int(p.stem) if p.stem.isdigit() else 0)
    intr = load_yaml(base / "calibration/intrinsics.yaml")["rgb_camera"]
    maps = mei_to_pinhole_maps(intr, int(intr["image_width"]), int(intr["image_height"]))
    return files, maps, 0.82  # crop bottom 18% (robot body) for legged/RC platforms


def main():
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    dev = "cuda"
    proc = AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")
    net = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf").to(dev).eval().half()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    n = 0
    for seq in TRAIN_SEQS:
        files, maps, keep = frames_of(seq)
        idx = np.linspace(0, len(files) - 1, min(PER_SEQ, len(files))).astype(int)
        batch, names = [], []
        for k, i in enumerate(idx):
            im = cv2.imread(str(files[i]), cv2.IMREAD_COLOR)
            if im is None:
                continue
            if maps is not None:
                im = cv2.remap(im, maps[0], maps[1], cv2.INTER_LINEAR)
                im = im[: int(im.shape[0] * keep)]
            g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            if g.std() < 12:  # skip frames that are already nearly blank
                continue
            batch.append(im)
            names.append(f"{seq}_{i:06d}")
            if len(batch) == 16 or k == len(idx) - 1:
                rgb = [cv2.cvtColor(b, cv2.COLOR_BGR2RGB) for b in batch]
                with torch.no_grad():
                    inp = proc(images=rgb, return_tensors="pt").to(dev)
                    disp = net(pixel_values=inp["pixel_values"].half()).predicted_depth.float()
                for b, nm, dsp in zip(batch, names, disp):
                    dsp = torch.nn.functional.interpolate(dsp[None, None], size=b.shape[:2], mode="bilinear")[0, 0].cpu().numpy()
                    dsp = (dsp - np.percentile(dsp, 1)) / max(np.percentile(dsp, 99) - np.percentile(dsp, 1), 1e-6)
                    depth = 1.0 / (np.clip(dsp, 0, 1) + 0.08)          # relative depth
                    depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-6)  # [0,1], 1 = far
                    cv2.imwrite(str(OUT / f"{nm}.png"), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY))
                    cv2.imwrite(str(OUT / f"{nm}_d.png"), (depth * 65535).astype(np.uint16))
                    n += 1
                batch, names = [], []
        print(seq, "total", n, flush=True)


if __name__ == "__main__":
    main()
