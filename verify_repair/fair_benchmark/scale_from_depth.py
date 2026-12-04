#!/usr/bin/env python3
"""Can a metric monocular depth prior recover the cross-gap scale WITHOUT a revisit?

For each observed segment (just before / just after the unobserved interval V): triangulate verified
SuperPoint+LightGlue matches between frames k and k+3 using the SLAM's own poses (DROID, arbitrary
scale), predict metric depth (Depth-Anything-V2-Metric-Indoor) at the same pixels, and take
scale = median(z_metric / z_slam). Relative cross-gap scale = scale_post / scale_pre, compared with
the revisit-based Sim(3) scale (0.124-0.137 on SmokeRoom). No GT used.
"""
import sys

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot

sys.path.insert(0, "/scratch/hanvitha/SLAM_Benchmark/scatterfeat")
from common import RESULTS, SeqInput, read_tum  # noqa: E402
from lightglue import LightGlue  # noqa: E402
from lightglue.superpoint import SuperPoint  # noqa: E402
from model import load_superpoint_from_onnx  # noqa: E402


def main():
    seqid, run = sys.argv[1], sys.argv[2]
    seq = SeqInput.load(seqid)
    N = len(seq.timestamps)
    ver = np.load(seq.root / "verifiability.npy")
    tt, xyz, q = read_tum(RESULTS / seqid / "droid" / run / "trajectory_final.txt")
    P, R = xyz, Rot.from_quat(q).as_matrix()
    low = ver < 30
    fps = 1.0 / np.median(np.diff(seq.timestamps))
    idxs = np.flatnonzero(low)
    for p_, q_ in zip(idxs[:-1], idxs[1:]):
        if 1 < q_ - p_ <= int(2 * fps):
            low[p_:q_] = True
    runs, s_ = [], None
    for k, v in enumerate(np.r_[low, False]):
        if v and s_ is None:
            s_ = k
        if not v and s_ is not None:
            runs.append((s_, k - 1)); s_ = None
    g0, g1 = max(runs, key=lambda r: r[1] - r[0])
    dev = "cuda"
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    proc = AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf")
    dnet = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf").to(dev).eval()
    sp = load_superpoint_from_onnx(SuperPoint(max_num_keypoints=1024), "/scratch/hanvitha/SLAM_Benchmark/Rover-SLAM/onnxmodel/superpoint.onnx").to(dev).eval()
    lg = LightGlue(features="superpoint").to(dev).eval()
    c = seq.calib
    K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])

    def seg_scale(frames):
        ratios = []
        for k in frames:
            j = k + 3
            A, B = cv2.imread(seq.images[k]), cv2.imread(seq.images[j])
            fa = sp({"image": torch.from_numpy(cv2.cvtColor(A, cv2.COLOR_BGR2GRAY)).float().div(255)[None, None].to(dev)})
            fb = sp({"image": torch.from_numpy(cv2.cvtColor(B, cv2.COLOR_BGR2GRAY)).float().div(255)[None, None].to(dev)})
            with torch.no_grad():
                m = lg({"image0": {**fa, "image_size": torch.tensor([[640, 392]], device=dev)},
                        "image1": {**fb, "image_size": torch.tensor([[640, 392]], device=dev)}})["matches"][0].cpu().numpy()
            if len(m) < 30:
                continue
            p0 = fa["keypoints"][0].detach().cpu().numpy()[m[:, 0]].astype(np.float64)
            p1 = fb["keypoints"][0].detach().cpu().numpy()[m[:, 1]].astype(np.float64)
            # SLAM relative pose (camera-to-world -> T_j<-k)
            Tk = np.eye(4); Tk[:3, :3], Tk[:3, 3] = R[k], P[k]
            Tj = np.eye(4); Tj[:3, :3], Tj[:3, 3] = R[j], P[j]
            T = np.linalg.inv(Tj) @ Tk
            if np.linalg.norm(T[:3, 3]) < 1e-6:
                continue
            Xh = cv2.triangulatePoints(K @ np.eye(3, 4), K @ T[:3], p0.T, p1.T)
            z = Xh[2] / Xh[3]
            # keep geometrically consistent points (reprojection in j < 2 px)
            Xc = (Xh[:3] / Xh[3]).T
            pj = (K @ (T[:3, :3] @ Xc.T + T[:3, 3:4])).T
            pj = pj[:, :2] / pj[:, 2:3]
            ok = (z > 0) & (np.linalg.norm(pj - p1, axis=1) < 2.0)
            if ok.sum() < 15:
                continue
            with torch.no_grad():
                inp = proc(images=cv2.cvtColor(A, cv2.COLOR_BGR2RGB), return_tensors="pt").to(dev)
                dm = dnet(**inp).predicted_depth
            dm = torch.nn.functional.interpolate(dm[None], size=A.shape[:2], mode="bilinear")[0, 0].cpu().numpy()
            zm = dm[p0[ok, 1].astype(int).clip(0, A.shape[0] - 1), p0[ok, 0].astype(int).clip(0, A.shape[1] - 1)]
            ratios.append(np.median(zm / z[ok]))
        return np.array(ratios)
    W = int(10 * fps)
    pre = list(range(max(0, g0 - W), g0 - 3, 3))
    post = list(range(g1 + 1, min(N - 3, g1 + 1 + W), 3))
    rp, rq = seg_scale(pre), seg_scale(post)
    s_pre, s_post = np.median(rp), np.median(rq)
    print(f"{seqid} {run}: V={g0}..{g1}  scale_pre={s_pre:.3f} (n={len(rp)}, IQR {np.percentile(rp,25):.3f}-{np.percentile(rp,75):.3f})  "
          f"scale_post={s_post:.3f} (n={len(rq)}, IQR {np.percentile(rq,25):.3f}-{np.percentile(rq,75):.3f})  "
          f"-> cross-gap scale (post->pre) = {s_post / s_pre:.3f}", flush=True)


if __name__ == "__main__":
    main()
