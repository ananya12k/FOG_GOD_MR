#!/usr/bin/env python3
"""Prepare identical inputs for every SLAM method on a SubT-MRS sequence.

* MEI fisheye -> virtual pinhole (f=320, same as the original harness)
* bottom rows containing the robot's own chassis are cropped (ego-vehicle mask)
* only the GT-covered *moving* window is kept (static start/end, where no
  monocular method can initialise, is excluded identically for all methods)
* a common temporal stride is applied
* GT is converted IMU->camera and interpolated at the exact frame timestamps
* per-frame visibility statistics are stored for smoke/clear stratification
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from common import BENCH, INPUTS, interpolate_poses, load_yaml, mei_to_pinhole_maps, write_tum

SEQS = {
    "SmokeRoom": dict(img="SmokeRoom/data/SmokeRoom_Folder/cam_0", gt="SmokeRoom/ground_truth/trajectory_imu.csv",
                      crop_bottom=392),
    "Multi_Floor": dict(img="Multi_Floor/data/Multi_Floor_Folder/cam_0", gt="Multi_Floor/ground_truth/trajectory_imu.csv",
                        crop_bottom=None),
    "Long_Corridor": dict(img="Long_Corridor/data/Long_Corridor_Folder/cam_0",
                          gt="Long_Corridor/ground_truth/SubT_MRS_Hawkins_Long_Corridor_RC/ground_truth_path.csv",
                          crop_bottom=None),
}

_MAPS = None


def _init(mx, my):
    global _MAPS
    _MAPS = (mx, my)


def visibility_stats(bgr):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    rms = float(g.std() / 255.0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    grad = float(np.mean(np.sqrt(gx * gx + gy * gy)) / 255.0)
    # dark-channel-prior transmission estimate (He et al.)
    f = bgr.astype(np.float32) / 255.0
    dark = cv2.erode(f.min(axis=2), np.ones((15, 15), np.uint8))
    flat = dark.reshape(-1)
    k = max(1, int(0.001 * flat.size))
    idx = np.argpartition(flat, -k)[-k:]
    A = np.maximum(f.reshape(-1, 3)[idx].mean(0), 1e-3)
    dark_n = cv2.erode((f / A).min(axis=2), np.ones((15, 15), np.uint8))
    t = np.clip(1.0 - 0.95 * dark_n, 0.0, 1.0)
    return rms, grad, float(t.mean()), float(np.mean(g) / 255.0)


def _work(job):
    src, dst, crop = job
    im = cv2.imread(src, cv2.IMREAD_COLOR)
    im = cv2.remap(im, _MAPS[0], _MAPS[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    if crop:
        im = im[:crop]
    if not Path(dst).exists():
        cv2.imwrite(dst, im)
    return visibility_stats(im)


def load_gt(path: Path):
    rows = []
    for line in path.read_text().splitlines():
        parts = [p for p in line.replace(",", " ").split() if p]
        try:
            vals = [float(p) for p in parts]
        except ValueError:
            continue
        if len(vals) >= 8:
            rows.append(vals[:8])
    a = np.asarray(rows)
    t = a[:, 0] * (1e-9 if np.median(a[:, 0]) > 1e15 else 1.0)
    return t, a[:, 1:4], a[:, 4:8]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequence", default="SmokeRoom", choices=list(SEQS))
    ap.add_argument("--strides", type=int, nargs="+", default=[2, 1])
    ap.add_argument("--speed-thresh", type=float, default=0.10, help="m/s; defines the moving window")
    ap.add_argument("--margin-s", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    cfg = SEQS[a.sequence]
    base = BENCH / a.sequence
    img_dir = BENCH / cfg["img"]
    cam_t = np.loadtxt(img_dir / "timestamps.txt") * 1e-9
    images = [img_dir / f"{i}.png" for i in range(len(cam_t))]
    assert all(p.exists() for p in (images[0], images[-1]))

    intr = load_yaml(base / "calibration/intrinsics.yaml")["rgb_camera"]
    extr = load_yaml(base / "calibration/extrinsics.yaml")
    W, H = int(intr["image_width"]), int(intr["image_height"])
    assert str(intr["model_type"]).upper() == "MEI"
    mx, my = mei_to_pinhole_maps(intr, W, H)

    # Ground truth: IMU body poses -> camera poses (T_w_c = T_w_i * T_i_c)
    gt_t, gt_xyz, gt_q = load_gt(BENCH / cfg["gt"])
    T_ic = np.asarray(extr["rgb_camera_to_imu"]["data"], float).reshape(4, 4)
    R_wi = Rotation.from_quat(gt_q).as_matrix()
    cam_xyz = gt_xyz + np.einsum("nij,j->ni", R_wi, T_ic[:3, 3])
    cam_q = Rotation.from_matrix(R_wi @ T_ic[:3, :3]).as_quat()

    valid, fx, fq = interpolate_poses(gt_t, cam_xyz, cam_q, cam_t, max_gap=0.05)
    # speed from body GT smoothed over 1 s
    sp = np.full(len(cam_t), 0.0)
    v = np.where(valid)[0]
    step = np.r_[0, np.linalg.norm(np.diff(fx[v], axis=0), axis=1) / np.maximum(np.diff(cam_t[v]), 1e-6)]
    k = max(1, int(round(1.0 / np.median(np.diff(cam_t)))))
    sp[v] = np.convolve(step, np.ones(k) / k, mode="same")
    moving = np.where(sp > a.speed_thresh)[0]
    t0 = cam_t[moving[0]] - a.margin_s
    t1 = cam_t[moving[-1]] + a.margin_s
    window = np.where(valid & (cam_t >= t0) & (cam_t <= t1))[0]
    print(f"{a.sequence}: moving window frames {window[0]}..{window[-1]} ({len(window)} frames, "
          f"{cam_t[window[-1]] - cam_t[window[0]]:.1f}s)")

    crop = cfg["crop_bottom"]
    out_img = INPUTS / f"{a.sequence}_images"
    out_img.mkdir(parents=True, exist_ok=True)
    jobs = [(str(images[i]), str(out_img / f"{i:06d}.png"), crop) for i in window]
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(mx, my)) as ex:
        stats = np.asarray(list(ex.map(_work, jobs, chunksize=32)))
    out_h = crop or H
    calib = dict(fx=320.0, fy=320.0, cx=W / 2.0, cy=H / 2.0, width=W, height=out_h,
                 note="virtual pinhole after MEI rectification; bottom rows cropped (cy unchanged)")

    for stride in a.strides:
        sel = window[::stride]
        sid = f"{a.sequence}_s{stride}"
        d = INPUTS / sid
        d.mkdir(parents=True, exist_ok=True)
        with (d / "manifest.csv").open("w") as h:
            for i in sel:
                h.write(f"{cam_t[i]:.9f},{out_img / f'{i:06d}.png'}\n")
        (d / "calib.json").write_text(json.dumps(calib, indent=2))
        write_tum(d / "gt_cam.txt", cam_t[sel], fx[sel], fq[sel])
        pos = {i: j for j, i in enumerate(window)}
        with (d / "labels.csv").open("w") as h:
            h.write("frame,source_index,timestamp,speed_mps,rms_contrast,grad_energy,dcp_transmission,brightness\n")
            for n, i in enumerate(sel):
                s = stats[pos[i]]
                h.write(f"{n},{i},{cam_t[i]:.9f},{sp[i]:.4f},{s[0]:.5f},{s[1]:.5f},{s[2]:.5f},{s[3]:.5f}\n")
        meta = dict(sequence=a.sequence, stride=stride, source_frames=len(cam_t), window=[int(window[0]), int(window[-1])],
                    frames=len(sel), fps=float(1.0 / np.median(np.diff(cam_t[sel]))), crop_bottom=crop,
                    gt_source=str(BENCH / cfg["gt"]), gt_frame="camera (IMU GT * T_imu_cam)",
                    speed_thresh=a.speed_thresh, margin_s=a.margin_s)
        (d / "meta.json").write_text(json.dumps(meta, indent=2))
        print(sid, meta)


if __name__ == "__main__":
    main()
