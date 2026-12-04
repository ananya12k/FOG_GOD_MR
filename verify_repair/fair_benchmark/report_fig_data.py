#!/usr/bin/env python3
"""Dataset samples: (row 1) SubT-MRS SmokeRoom real smoke; (row 2) LVS same frame at four fog levels;
(row 3) SubT-MRS clean training frame + DHS synthetic scattering at three densities."""
import sys, random
import cv2, numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/scratch/hanvitha/SLAM_Benchmark/scatterfeat")
from fog import synth_scattering
from common import SeqInput
OUT = "/scratch/hanvitha/SLAM_Benchmark/docs/report"
rd = lambda p, g=False: cv2.imread(p, 0) if g else cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
fig, axs = plt.subplots(4, 4, figsize=(6.8, 5.0))
q = SeqInput.load("SmokeRoom_s2")
for a, (k, t) in zip(axs[0], [(1700, "before the smoke"), (2060, "smoke onset"), (2257, "dense smoke"), (2700, "after the smoke")]):
    a.imshow(rd(q.images[k])); a.set_title(f"SmokeRoom s2: {t}", fontsize=6.5)
for a, lv in zip(axs[1], ["none", "light", "mid", "dense"]):
    qq = SeqInput.load(f"LVS_TempleMedium_{lv}"); a.imshow(rd(qq.images[120])); a.set_title(f"LVS TempleMedium: {lv}", fontsize=6.5)
import glob
sys.path.insert(0, "/scratch/hanvitha/SLAM_Benchmark/scatterfeat"); from fog_vol import synth_volumetric
files = sorted(p for p in glob.glob("/scratch/hanvitha/SLAM_Benchmark/scatterfeat/data/train_pool/Multi_Floor*.png") if not p.endswith("_d.png"))
p = files[len(files) // 4]; g = rd(p, True).astype(np.float32) / 255; d = cv2.imread(p[:-4] + "_d.png", -1).astype(np.float32) / 65535
J = torch.from_numpy(g)[None, None].cuda(); D = torch.from_numpy(d)[None, None].cuda()
axs[2, 0].imshow(g, cmap="gray", vmin=0, vmax=1); axs[2, 0].set_title("SubT-MRS training frame (clear)", fontsize=6.5)
for a, (b, lab) in zip(axs[2, 1:], [(0.05, "light"), (0.15, "medium"), (0.4, "dense")]):
    torch.manual_seed(7); I = synth_volumetric(J, D, beta=b, light=0.0, sensor=False)[0][0, 0].cpu().numpy()
    a.imshow(I, cmap="gray", vmin=0, vmax=1); a.set_title(f"synthetic fog only ({lab})", fontsize=6.5)
axs[3, 0].axis("off")
for a, (kw, lab) in zip(axs[3, 1:], [(dict(beta=0.15, light=1.4, sensor=False), "+ on-board light backscatter"),
                                     (dict(beta=0.15, light=0.0, sensor=True), "+ sensor noise and auto-exposure"),
                                     (dict(beta=0.15, light=1.4, sensor=True), "all effects (as in training)")]):
    torch.manual_seed(7); I = synth_volumetric(J, D, **kw)[0][0, 0].cpu().numpy()
    a.imshow(I, cmap="gray", vmin=0, vmax=1); a.set_title(lab, fontsize=6.5)
for a in axs.ravel(): a.axis("off")
fig.tight_layout(pad=0.3); fig.savefig(f"{OUT}/f_data.png", dpi=220); print("ok", p)
