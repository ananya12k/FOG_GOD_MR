#!/usr/bin/env python3
"""DROID-SLAM on a prepared manifest (identical frames to ORB/Rover).
Uses the official demo resize (~384x512 area) and default parameters of the
original harness. Writes trajectory_final.txt for every manifest frame."""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

BENCH = Path("/scratch/hanvitha/SLAM_Benchmark")
DROID_ROOT = Path(__import__("os").environ.get("DROID_ROOT", str(BENCH / "DROID-SLAM")))
sys.path.insert(0, str(DROID_ROOT / "droid_slam"))
sys.path.insert(0, str(Path(__file__).parent))
from droid import Droid  # noqa: E402
from common import SeqInput  # noqa: E402


def stream(seq):
    c = seq.calib
    K = np.array([c["fx"], c["fy"], c["cx"], c["cy"]], np.float32)
    for i, p in enumerate(seq.images):
        im = cv2.imread(p, cv2.IMREAD_COLOR)
        h0, w0 = im.shape[:2]
        s = np.sqrt((384.0 * 512.0) / (h0 * w0))
        h1, w1 = int(h0 * s), int(w0 * s)
        im = cv2.resize(im, (w1, h1), interpolation=cv2.INTER_AREA)[: h1 - h1 % 8, : w1 - w1 % 8]
        k = K.copy()
        k[0::2] *= w1 / w0
        k[1::2] *= h1 / h0
        yield i, torch.as_tensor(im).permute(2, 0, 1)[None], torch.as_tensor(k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seq = SeqInput.load(a.seq)
    out = Path(a.out)
    first = next(iter(stream(seq)))

    class A:
        pass
    args = A()
    args.weights = str(BENCH / "DROID-SLAM/droid.pth")
    args.buffer = 512  # DROID default (original harness); never overridden
    args.image_size = [first[1].shape[2], first[1].shape[3]]
    args.disable_vis = True
    args.beta = 0.3
    args.filter_thresh = 2.4
    args.warmup = 8
    args.keyframe_thresh = 4.0
    args.frontend_thresh = 16.0
    args.frontend_window = 25
    args.frontend_radius = 2
    args.frontend_nms = 1
    args.backend_thresh = 22.0
    args.backend_radius = 2
    args.backend_nms = 3
    args.upsample = False
    args.stereo = False
    droid = Droid(args)
    ms = []
    for t, im, k in stream(seq):
        torch.cuda.synchronize()
        b = time.perf_counter()
        droid.track(t, im, intrinsics=k)
        torch.cuda.synchronize()
        ms.append(1000 * (time.perf_counter() - b))
    nkf = droid.video.counter.value
    tb = time.perf_counter()
    poses = droid.terminate(stream(seq))
    term = time.perf_counter() - tb
    finite = np.all(np.isfinite(poses), axis=1)
    with (out / "trajectory_final.txt").open("w") as h:
        h.write("# timestamp tx ty tz qx qy qz qw\n")
        for ts, p, ok in zip(seq.timestamps, poses, finite):
            if ok:
                h.write(f"{ts:.9f} " + " ".join(f"{v:.9f}" for v in p) + "\n")
    per = np.asarray(ms) + 1000 * term / len(ms)
    with (out / "frame_stats.csv").open("w") as h:
        h.write("frame_index,timestamp_s,tracking_state,tracking_state_name,pose_valid,tracking_succeeded,processing_ms,tracked_map_points\n")
        for i, (ts, ok) in enumerate(zip(seq.timestamps, finite)):
            h.write(f"{i},{ts:.9f},{int(ok)},{'DROID_POSE' if ok else 'DROID_NO_POSE'},{int(ok)},{int(ok)},{per[i]:.3f},\n")
    print(f"keyframes={nkf} terminate_s={term:.1f} fps={len(ms) / (sum(ms) / 1000 + term):.2f}")


if __name__ == "__main__":
    main()
