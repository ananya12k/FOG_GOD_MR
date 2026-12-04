#!/usr/bin/env python3
"""Runs the ORIGINAL DROID-SLAM exactly as droid_runner.py does (same frames, same parameters) and additionally
exports its keyframe map for figures: keyframe timestamps/indices, camera-to-world poses, per-keyframe camera-frame
points (from DROID's own depth, filtered with DROID's own multi-view consistency filter as in its visualiser) and
colours. Nothing in DROID is changed. Output: <out>/droid_map.npz and <out>/trajectory_final.txt"""
import argparse, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
import droid_runner as R
from common import SeqInput
from lietorch import SE3
import droid_backends
from droid import Droid

ap = argparse.ArgumentParser(); ap.add_argument("--seq", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
seq = SeqInput.load(a.seq); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
first = next(iter(R.stream(seq)))
class A: pass
args = A(); args.weights = str(R.BENCH / "DROID-SLAM/droid.pth"); args.buffer = 512; args.image_size = [first[1].shape[2], first[1].shape[3]]
args.disable_vis = True; args.beta = 0.3; args.filter_thresh = 2.4; args.warmup = 8; args.keyframe_thresh = 4.0
args.frontend_thresh = 16.0; args.frontend_window = 25; args.frontend_radius = 2; args.frontend_nms = 1
args.backend_thresh = 22.0; args.backend_radius = 2; args.backend_nms = 3; args.upsample = False; args.stereo = False
droid = Droid(args)
for t, im, k in R.stream(seq):
    droid.track(t, im, intrinsics=k)
poses = droid.terminate(R.stream(seq))
v = droid.video; n = v.counter.value
with torch.no_grad():
    idx = torch.arange(n, device="cuda")
    P = torch.index_select(v.poses, 0, idx); Dp = torch.index_select(v.disps, 0, idx)
    pts_w = droid_backends.iproj(SE3(P).inv().data, Dp, v.intrinsics[0]).cpu().numpy()          # world points (DROID frame)
    thresh = 0.005 * torch.ones_like(Dp.mean(dim=[1, 2]))
    cnt = droid_backends.depth_filter(v.poses, v.disps, v.intrinsics[0], idx, thresh).cpu()
    mask = ((cnt >= 2) & (Dp.cpu() > .5 * Dp.cpu().mean(dim=[1, 2], keepdim=True))).numpy()
    c2w = SE3(P).inv().matrix().cpu().numpy()
    img = torch.index_select(v.images, 0, idx).cpu()[:, [2, 1, 0], 3::8, 3::8].permute(0, 2, 3, 1).numpy()
tst = v.tstamp[:n].cpu().numpy().astype(int)
# camera-frame points so that any other pose estimate can place them
pts_c = np.einsum("nij,nhwj->nhwi", np.linalg.inv(c2w)[:, :3, :3], pts_w) + np.linalg.inv(c2w)[:, None, None, :3, 3]
np.savez_compressed(out / "droid_map.npz", kf=tst, c2w=c2w, pts_c=pts_c.astype(np.float32), mask=mask, rgb=img.astype(np.uint8))
fin = np.all(np.isfinite(poses), axis=1)
with (out / "trajectory_final.txt").open("w") as h:
    h.write("# timestamp tx ty tz qx qy qz qw\n")
    for ts, p, ok in zip(seq.timestamps, poses, fin):
        if ok: h.write(f"{ts:.9f} " + " ".join(f"{x:.9f}" for x in p) + "\n")
print("keyframes", n, "points kept", int(mask.sum()))
