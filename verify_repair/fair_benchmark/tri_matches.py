#!/usr/bin/env python3
"""Cache geometrically verified SuperPoint+LightGlue matches between frame k and k+d (d=1..DMAX).

Output inputs/<seq>/tri_matches.npz:
  kp_<k>        : (n,2) float32 keypoints of frame k
  m_<k>_<d>     : (m,2) int32 indices (into kp_k, kp_{k+d}) surviving essential-matrix RANSAC
Independent of any SLAM output (images + intrinsics only), so shared by all runs.
"""
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, "/scratch/hanvitha/SLAM_Benchmark/scatterfeat")
from common import SeqInput  # noqa: E402
from lightglue import LightGlue  # noqa: E402
from lightglue.superpoint import SuperPoint  # noqa: E402
from model import load_superpoint_from_onnx  # noqa: E402
RUNS_DIR = __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "scatterfeat", "runs")  # FogFeat checkpoints: verify_repair/scatterfeat/runs/<name>/last.pt

DMAX = 4


def sin_norm(gray, sigma=16.0, k=3.0, eps=2.0 / 255):
    """Scattering-invariant local affine normalisation (matching module only; the SLAM sees raw frames)."""
    I = gray.astype(np.float32) / 255
    mu = cv2.GaussianBlur(I, (0, 0), sigma)
    s = np.sqrt(np.maximum(cv2.GaussianBlur(I * I, (0, 0), sigma) - mu * mu, 0))
    hp = I - cv2.GaussianBlur(I, (0, 0), 1.0)
    sn = 1.4826 * np.median(np.abs(hp - np.median(hp)))
    return (np.clip(0.5 + 0.18 * (I - mu) / (s + k * sn + eps), 0, 1) * 255).astype(np.uint8)


SIN = "--sin" in sys.argv
DET = next((a.split("=")[1] for a in sys.argv if a.startswith("--det=")), "sp")   # sp | aliked | disk
FTH = next((float(a.split("=")[1]) for a in sys.argv if a.startswith("--fth=")), None)  # match confidence threshold (default 0.1)
GLUE = next((a.split("=")[1] for a in sys.argv if a.startswith("--glue=")), None)  # fine-tuned matcher (scatterfeat/runs/<GLUE>/last.pt)
FEATW = next((a.split("=")[1] for a in sys.argv if a.startswith("--featw=")), None)  # FogFeat extractor (scatterfeat/runs/<FEATW>/last.pt)


@torch.no_grad()
def main(seqid):
    seq = SeqInput.load(seqid)
    if FEATW:
        out_p = seq.root / f"tri_matches_{DET}_{FEATW}{'_sin' if SIN else ''}.npz"
    elif GLUE:
        out_p = seq.root / f"tri_matches_{DET}_{GLUE}{'_sin' if SIN else ''}{f'_t{FTH:g}' if FTH else ''}.npz"
    elif DET == "sp":
        out_p = seq.root / ("tri_matches_sin.npz" if SIN else "tri_matches.npz")
    else:
        out_p = seq.root / f"tri_matches_{DET}{'_sin' if SIN else ''}.npz"
    if out_p.exists():
        print("exists", out_p); return
    dev = "cuda"
    if DET == "sp":
        sp = load_superpoint_from_onnx(SuperPoint(max_num_keypoints=1024),
                                       "/scratch/hanvitha/SLAM_Benchmark/Rover-SLAM/onnxmodel/superpoint.onnx").to(dev).eval()
        lg = LightGlue(features="superpoint").to(dev).eval()
    else:
        from lightglue import ALIKED, DISK
        sp = (ALIKED(max_num_keypoints=2048, detection_threshold=0.0) if DET == "aliked" else DISK(max_num_keypoints=2048)).to(dev).eval()
        lg = LightGlue(features=DET).to(dev).eval()
    if GLUE:   # FogGlue: same architecture, fine-tuned weights; no adaptive depth/width (trained without them)
        lg = LightGlue(features="superpoint" if DET == "sp" else DET, depth_confidence=-1, width_confidence=-1, filter_threshold=FTH or 0.1).to(dev).eval()
        lg.load_state_dict(torch.load(f"{RUNS_DIR}/{GLUE}/last.pt", map_location=dev))
    if FEATW:  # FogFeat: fine-tuned extractor weights, pretrained matcher unchanged
        sp.load_state_dict(torch.load(f"{RUNS_DIR}/{FEATW}/last.pt", map_location=dev))
        sp.eval()
    c = seq.calib
    K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])
    N = len(seq.images)
    feats, out = {}, {}

    def feat(k):
        if k not in feats:
            g = cv2.imread(seq.images[k], cv2.IMREAD_GRAYSCALE)
            if SIN:
                g = sin_norm(g)
            if DET == "sp":
                f = sp({"image": torch.from_numpy(g).float().div(255)[None, None].to(dev)})
            else:
                f = sp.extract(torch.from_numpy(cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)).permute(2, 0, 1).float().div(255)[None].to(dev))
            f["image_size"] = torch.tensor([[g.shape[1], g.shape[0]]], device=dev)
            feats[k] = f
            out[f"kp_{k}"] = f["keypoints"][0].cpu().numpy().astype(np.float32)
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
    for s in [a for a in sys.argv[1:] if not a.startswith("--")]:
        main(s)
