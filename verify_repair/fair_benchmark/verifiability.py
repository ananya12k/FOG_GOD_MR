#!/usr/bin/env python3
"""Per-frame geometric verifiability: essential-matrix RANSAC inliers between frame k and k+3
(SuperPoint + LightGlue). Image-only, no GT. Saved to inputs/<seq>/verifiability.npy"""
import sys
import cv2, numpy as np, torch
sys.path.insert(0, "/scratch/hanvitha/SLAM_Benchmark/scatterfeat")
from common import SeqInput
from lightglue import LightGlue
from lightglue.superpoint import SuperPoint
from model import load_superpoint_from_onnx
seq = SeqInput.load(sys.argv[1]); dev = "cuda"; D = 3
sp = load_superpoint_from_onnx(SuperPoint(max_num_keypoints=1024), "/scratch/hanvitha/SLAM_Benchmark/Rover-SLAM/onnxmodel/superpoint.onnx").to(dev).eval()
lg = LightGlue(features="superpoint").to(dev).eval()
c = seq.calib; K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])
F = {}
def feat(i):
    if i not in F:
        g = torch.from_numpy(cv2.imread(seq.images[i], 0)).float().div(255)[None, None].to(dev)
        with torch.no_grad(): F[i] = sp({"image": g})
        F.pop(i - 2 * D, None)
    return F[i]
N = len(seq.images); inl = np.zeros(N)
for k in range(N - D):
    a, b = feat(k), feat(k + D)
    with torch.no_grad():
        m = lg({"image0": {**a, "image_size": torch.tensor([[640, 392]], device=dev)}, "image1": {**b, "image_size": torch.tensor([[640, 392]], device=dev)}})["matches"][0].cpu().numpy()
    if len(m) >= 8:
        p0 = a["keypoints"][0].cpu().numpy()[m[:, 0]].astype(np.float64); p1 = b["keypoints"][0].cpu().numpy()[m[:, 1]].astype(np.float64)
        E, mask = cv2.findEssentialMat(p0, p1, K, cv2.RANSAC, 0.999, 1.0)
        inl[k] = 0 if mask is None else mask.sum()
inl[N - D:] = inl[N - D - 1]
np.save(seq.root / "verifiability.npy", inl); print(sys.argv[1], "done; frames with <30 inliers:", int((inl < 30).sum()), "/", N)
