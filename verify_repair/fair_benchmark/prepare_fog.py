#!/usr/bin/env python3
"""T2: controlled fog on SubT-MRS SmokeRoom's CLEAR segment (source frames 2772-5400).

These frames are never used for training (synthetic training uses other SubT-MRS sequences;
real adaptation uses SmokeRoom frames >= 7200). To reduce bias toward the training synthesis,
the test fog is the standard homogeneous Koschmieder model I = J t + A (1 - t), t = exp(-beta d),
with depth from a DIFFERENT network (Depth-Anything-V2-Base; training used -Small), a temporally
smoothed per-frame depth normalisation (no flicker), no heterogeneity and no exposure tricks.
"""
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from common import INPUTS

SRC = "SmokeRoom_s2"
LAST_SRC = 5400
import os
BANK = os.environ.get("FOG_BANK") == "1"
BETAS = {"bank": None} if BANK else {"light": 0.6, "medium": 1.2, "dense": 2.2}


def beta_of(k, t_rel):
    """fog bank: light fog (0.6) everywhere; a ~25 s very dense bank (6.0) centred in the segment,
    with 4 s smooth ramps (the vehicle drives into and out of the bank)."""
    c, half, ramp = 0.5 * T_END, 12.5, 4.0
    d = abs(t_rel - c)
    w = 1.0 if d <= half else (0.0 if d >= half + ramp else 0.5 * (1 + np.cos(np.pi * (d - half) / ramp)))
    return 0.6 + w * (6.0 - 0.6)
AIRLIGHT = 0.82


def main():
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    dev = "cuda"
    proc = AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Base-hf")
    net = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Base-hf").to(dev).eval().half()
    src = INPUTS / SRC
    lab = pd.read_csv(src / "labels.csv")
    keep = lab.source_index.values <= LAST_SRC
    man = [l for l in (src / "manifest.csv").read_text().splitlines() if l.strip()]
    gt = [l for l in (src / "gt_cam.txt").read_text().splitlines() if l.strip() and not l.startswith("#")]
    sel = np.where(keep)[0]
    global T_END
    tsel = np.array([float(man[i].split(",")[0]) for i in sel])
    T_END = tsel[-1] - tsel[0]
    outs = {k: INPUTS / f"SmokeRoomFog{k.capitalize()}_s2" for k in BETAS}
    for k, d in outs.items():
        (d / "images").mkdir(parents=True, exist_ok=True)
    scale_ema = None
    rows = {k: [] for k in BETAS}
    for n, i in enumerate(sel):
        ts, path = man[i].split(",", 1)
        bgr = cv2.imread(path)
        with torch.no_grad():
            inp = proc(images=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), return_tensors="pt").to(dev)
            disp = net(pixel_values=inp["pixel_values"].half()).predicted_depth.float()
        disp = torch.nn.functional.interpolate(disp[None], size=bgr.shape[:2], mode="bilinear")[0, 0].cpu().numpy()
        disp = np.maximum(disp, 1e-3)
        med = float(np.median(disp))
        scale_ema = med if scale_ema is None else 0.9 * scale_ema + 0.1 * med    # temporally smoothed
        depth = np.clip(scale_ema / disp, 0.05, 8.0)                               # ~1 at median depth
        J = bgr.astype(np.float32) / 255
        for k, beta in BETAS.items():
            if beta is None:
                beta = beta_of(n, float(ts) - tsel[0])
            t = np.exp(-beta * depth)[..., None]
            I = J * t + AIRLIGHT * (1 - t)
            I = np.clip(I + np.random.default_rng(n).normal(0, 0.004, I.shape), 0, 1)
            p = outs[k] / "images" / Path(path).name
            cv2.imwrite(str(p), (I * 255).round().astype(np.uint8))
            rows[k].append(f"{ts},{p}")
    for k, d in outs.items():
        (d / "manifest.csv").write_text("\n".join(rows[k]) + "\n")
        (d / "gt_cam.txt").write_text("# timestamp tx ty tz qx qy qz qw\n" + "\n".join(gt[i] for i in sel) + "\n")
        l2 = lab[keep].copy()
        l2["frame"] = np.arange(len(l2))
        l2.to_csv(d / "labels.csv", index=False)   # visibility classes from the CLEAR source (fog is uniform)
        shutil.copy(src / "calib.json", d / "calib.json")
        meta = json.loads((src / "meta.json").read_text())
        meta.update(frames=int(keep.sum()), fog_beta=BETAS[k] if BETAS[k] is not None else "bank: 0.6 base, 6.0 in a 25 s bank at mid-segment, 4 s ramps", airlight=AIRLIGHT,
                    depth_model="Depth-Anything-V2-Base", note="T2 controlled homogeneous fog on clear SmokeRoom frames <= 5400")
        (d / "meta.json").write_text(json.dumps(meta, indent=2))
        print(d, len(rows[k]))


if __name__ == "__main__":
    main()
