#!/usr/bin/env python3
"""Run DROID-SLAM reproducibly on a SubT-MRS benchmark sequence."""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch


HARNESS_ROOT = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get("DROID_SLAM_ROOT", HARNESS_ROOT / "third_party" / "DROID-SLAM")).resolve()
SUITE_ROOT = HARNESS_ROOT
ORB_ROOT = Path(os.environ.get("ORB_SLAM3_ROOT", HARNESS_ROOT / "third_party" / "ORB_SLAM3")).resolve()
sys.path.insert(0, str(ROOT / "droid_slam"))
sys.path.insert(0, str(HARNESS_ROOT / "runners" / "orb_slam3"))

import droid_backends  # noqa: E402
from lietorch import SE3  # noqa: E402
from droid import Droid  # noqa: E402
import benchmark as subt_benchmark  # noqa: E402


def git_commit(path: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return None


def build_mei_maps(dataset):
    if dataset.camera_model != "MEI":
        return None
    rgb = dataset.intrinsics
    mirror = rgb["mirror_parameters"]
    distortion = rgb["distortion_parameters"]
    projection = rgb["projection_parameters"]
    xi = float(mirror["xi"])
    k1 = float(distortion.get("k1", 0.0))
    k2 = float(distortion.get("k2", 0.0))
    p1 = float(distortion.get("p1", 0.0))
    p2 = float(distortion.get("p2", 0.0))
    gamma1 = float(projection["gamma1"])
    gamma2 = float(projection["gamma2"])
    u0 = float(projection["u0"])
    v0 = float(projection["v0"])

    # This is intentionally identical to the ORB-SLAM3 benchmark rectifier.
    u, v = np.meshgrid(
        np.arange(dataset.width, dtype=np.float64),
        np.arange(dataset.height, dtype=np.float64),
    )
    fx = fy = 320.0
    cx = dataset.width / 2.0
    cy = dataset.height / 2.0
    x_ray = (u - cx) / fx
    y_ray = (v - cy) / fy
    norm = np.sqrt(x_ray * x_ray + y_ray * y_ray + 1.0)
    denominator = 1.0 + xi * norm
    x = x_ray / denominator
    y = y_ray / denominator
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2
    xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    return (gamma1 * xd + u0).astype(np.float32), (gamma2 * yd + v0).astype(np.float32)


def virtual_intrinsics(dataset) -> np.ndarray:
    if dataset.camera_model == "MEI":
        return np.asarray(
            [320.0, 320.0, dataset.width / 2.0, dataset.height / 2.0],
            dtype=np.float32,
        )
    projection = dataset.intrinsics["projection_parameters"]
    return np.asarray(
        [
            projection.get("fx", projection.get("gamma1")),
            projection.get("fy", projection.get("gamma2")),
            projection.get("cx", projection.get("u0")),
            projection.get("cy", projection.get("v0")),
        ],
        dtype=np.float32,
    )


class ImageStream:
    def __init__(self, dataset, selected: list[int]):
        self.dataset = dataset
        self.selected = selected
        self.maps = build_mei_maps(dataset)
        self.calibration = virtual_intrinsics(dataset)
        self.output_size = None

    def __iter__(self):
        for local_index, source_index in enumerate(self.selected):
            path = self.dataset.images[source_index]
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"unreadable image: {path}")
            if self.maps is not None:
                image = cv2.remap(
                    image,
                    self.maps[0],
                    self.maps[1],
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                )

            h0, w0 = image.shape[:2]
            resize_scale = np.sqrt((384.0 * 512.0) / (h0 * w0))
            h1, w1 = int(h0 * resize_scale), int(w0 * resize_scale)
            image = cv2.resize(image, (w1, h1), interpolation=cv2.INTER_AREA)
            image = image[: h1 - h1 % 8, : w1 - w1 % 8]
            self.output_size = [int(image.shape[0]), int(image.shape[1])]

            intrinsics = self.calibration.copy()
            intrinsics[0::2] *= w1 / w0
            intrinsics[1::2] *= h1 / h0
            tensor = torch.as_tensor(image).permute(2, 0, 1)
            # DROID internally uses ordinal frame times; original times are restored
            # when writing the final TUM trajectory.
            yield local_index, tensor[None], torch.as_tensor(intrinsics)


def droid_arguments(cli, image_size):
    class Arguments:
        pass

    args = Arguments()
    args.weights = str(ROOT / "droid.pth")
    args.buffer = cli.buffer
    args.image_size = image_size
    args.disable_vis = True
    args.beta = 0.3
    args.filter_thresh = cli.filter_thresh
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
    return args


def write_csvs(output: Path, dataset, selected, poses, processing_ms, keyframes):
    finite = np.all(np.isfinite(poses), axis=1)
    frame_header = [
        "frame_index", "timestamp_s", "tracking_state", "tracking_state_name",
        "pose_valid", "tracking_succeeded", "processing_ms", "tracked_map_points",
    ]
    feature_header = [
        "frame_index", "timestamp_s", "detected_orb_keypoints", "tracked_keypoints",
        "grid_coverage_8x6", "pose_optimizer_candidates", "pose_optimizer_accepted",
        "pose_optimizer_rejected", "pose_optimizer_inlier_ratio", "descriptor_distance_mean",
        "descriptor_distance_median", "map_point_frame_lifetime_mean",
        "map_point_frame_lifetime_median", "map_point_observations_mean",
        "map_point_observations_median", "reprojection_mean_px", "reprojection_median_px",
        "reprojection_rmse_px",
    ]
    mapping_header = [
        "frame_index", "timestamp_s", "active_keyframes", "valid_map_points", "atlas_maps",
        "map_change_index", "map_points_created", "map_points_culled", "local_ba_count",
        "local_ba_runtime_ms", "loop_closure_count",
    ]
    keyframes = np.sort(np.asarray(keyframes, dtype=np.float64))
    with (output / "frame_stats.csv").open("w", newline="") as frames, \
         (output / "feature_stats.csv").open("w", newline="") as features, \
         (output / "mapping_stats.csv").open("w", newline="") as mapping:
        fw, xw, mw = csv.writer(frames), csv.writer(features), csv.writer(mapping)
        fw.writerow(frame_header)
        xw.writerow(feature_header)
        mw.writerow(mapping_header)
        for local_index, source_index in enumerate(selected):
            timestamp = float(dataset.timestamps[source_index])
            valid = bool(finite[local_index])
            fw.writerow([
                local_index, f"{timestamp:.12f}", int(valid),
                "DROID_POSE_AVAILABLE" if valid else "DROID_NO_POSE",
                int(valid), int(valid), f"{processing_ms[local_index]:.6f}", "",
            ])
            xw.writerow([local_index, f"{timestamp:.12f}"] + [""] * (len(feature_header) - 2))
            keyframe_count = int(np.searchsorted(keyframes, local_index, side="right"))
            mw.writerow([
                local_index, f"{timestamp:.12f}", keyframe_count, "", 1, "", "", "", "", "", "",
            ])
    return finite


def write_trajectory(path: Path, timestamps, poses, finite):
    with path.open("w") as handle:
        handle.write("# timestamp tx ty tz qx qy qz qw\n")
        for timestamp, pose, valid in zip(timestamps, poses, finite):
            if valid:
                handle.write(
                    f"{timestamp:.12f} " + " ".join(f"{value:.9f}" for value in pose) + "\n"
                )


def export_dense_map(droid, images, output, max_points=300000):
    """Export filtered DROID points and colors after global optimization."""
    keyframes=droid.video.counter.value
    if keyframes<2: raise RuntimeError("cannot export map with fewer than two keyframes")
    with torch.no_grad(), droid.video.get_lock():
        poses=droid.video.poses[:keyframes].clone(); disps=droid.video.disps[:keyframes].clone(); intrinsics=droid.video.intrinsics[0].clone()
    if len(images)!=keyframes: raise RuntimeError(f"map image/keyframe mismatch: {len(images)} images for {keyframes} keyframes")
    images=images.to(device=poses.device)
    points=droid_backends.iproj(SE3(poses).inv().data,disps,intrinsics)
    index=torch.arange(keyframes,device=poses.device); threshold=2.0*torch.ones_like(disps.mean(dim=[1,2]))
    counts=droid_backends.depth_filter(poses,disps,intrinsics,index,threshold)
    mask=(counts>=2) & (disps>0.5*disps.mean(dim=[1,2],keepdim=True))
    colors=images[:,[2,1,0],3::8,3::8].permute(0,2,3,1)
    points=points[mask].detach().cpu().numpy().astype(np.float32); colors=(colors[mask].detach().cpu().numpy()/255.0).astype(np.float32)
    centers=SE3(poses).inv().matrix()[:,:3,3].detach().cpu().numpy().astype(np.float32)
    if len(points)>max_points:
        keep=np.random.default_rng(0).choice(len(points),max_points,replace=False); points,colors=points[keep],colors[keep]
    output.parent.mkdir(parents=True,exist_ok=True); np.savez_compressed(output,points=points,colors=colors,camera_centers=centers)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", choices=subt_benchmark.SEQUENCES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--buffer", type=int, default=512)
    parser.add_argument("--filter-thresh", type=float, default=2.4)
    parser.add_argument("--association-tolerance", type=float, default=0.03); parser.add_argument("--export-dense-map", type=Path, help="write a filtered colored DROID dense map (.npz) after global optimization")
    parser.add_argument("--overwrite", action="store_true")
    cli = parser.parse_args()

    if cli.output.exists():
        if not cli.overwrite:
            raise FileExistsError(f"output exists: {cli.output}; pass --overwrite")
        shutil.rmtree(cli.output)
    cli.output.mkdir(parents=True)

    dataset = subt_benchmark.discover(cli.sequence)
    stop = len(dataset.images)
    if cli.max_frames is not None:
        stop = min(stop, cli.start_frame + cli.max_frames * cli.stride)
    selected = list(range(cli.start_frame, stop, cli.stride))
    if len(selected) < 9:
        raise ValueError("DROID-SLAM requires at least 9 selected frames")

    stream = ImageStream(dataset, selected)
    first = next(iter(stream))
    args = droid_arguments(cli, [first[1].shape[2], first[1].shape[3]])
    gt_frame = "imu" if cli.sequence in ("Multi_Floor", "SmokeRoom", "Long_Corridor") else "camera"
    metadata = {
        "method": "DROID-SLAM",
        "sequence": cli.sequence,
        "source_frames": len(dataset.images),
        "selected_frames": len(selected),
        "start_frame": cli.start_frame,
        "stride": cli.stride,
        "buffer": cli.buffer,
        "filter_thresh": cli.filter_thresh,
        "backend_memory_optimization": "release unused full-resolution buffers and offload read-only frontend hidden states during global BA; low-memory backend batch size 2 instead of 8",
        "image_size_after_preprocessing": args.image_size,
        "camera_preprocessing": "MEI-to-pinhole then official DROID resize" if stream.maps is not None else "official DROID resize",
        "ground_truth": str(dataset.ground_truth) if dataset.ground_truth else None,
        "ground_truth_frame": gt_frame,
        "tracking_success_definition": "finite final pose availability; DROID-SLAM does not expose an ORB-style native tracking-loss state",
        "unavailable_metrics": "ORB features, sparse matches, map points, and native loss/recovery states are not exposed by DROID-SLAM",
        "droid_commit": git_commit(ROOT),
        "checkpoint": str(ROOT / "droid.pth"),
        "checkpoint_bytes": (ROOT / "droid.pth").stat().st_size,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "status": "running",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (cli.output / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with (cli.output / "manifest.csv").open("w") as handle:
        for index in selected:
            handle.write(f"{dataset.timestamps[index]:.12f},{dataset.images[index]}\n")

    wall_start = time.perf_counter()
    initialization_start = time.perf_counter()
    droid = Droid(args)
    torch.cuda.synchronize()
    initialization_seconds = time.perf_counter() - initialization_start

    track_ms = []
    for tstamp, image, intrinsics in stream:
        torch.cuda.synchronize()
        begin = time.perf_counter()
        droid.track(tstamp, image, intrinsics=intrinsics)
        torch.cuda.synchronize()
        track_ms.append(1000.0 * (time.perf_counter() - begin))

    keyframe_count = droid.video.counter.value
    keyframe_tstamps = droid.video.tstamp[:keyframe_count].detach().cpu().numpy().copy(); map_images=droid.video.images[:keyframe_count].detach().cpu().clone() if cli.export_dense_map else None
    if keyframe_count < args.warmup:
        raise RuntimeError(
            f"DROID-SLAM did not initialize: only {keyframe_count} motion-filtered "
            f"keyframes were accepted (warmup requires {args.warmup})"
        )
    termination_start = time.perf_counter()
    poses = droid.terminate(iter(stream))
    torch.cuda.synchronize()
    termination_seconds = time.perf_counter() - termination_start;    cli.export_dense_map and export_dense_map(droid,map_images,cli.export_dense_map)
    wall_seconds = time.perf_counter() - wall_start
    if len(poses) != len(selected):
        raise RuntimeError(f"DROID returned {len(poses)} poses for {len(selected)} frames")

    # Offline global BA and trajectory filling are essential computation. Share
    # their cost across frames so processing FPS reflects the complete pipeline.
    processing_ms = np.asarray(track_ms) + 1000.0 * termination_seconds / len(selected)
    finite = write_csvs(
        cli.output, dataset, selected, poses, processing_ms, keyframe_tstamps
    )
    timestamps = dataset.timestamps[selected]
    write_trajectory(cli.output / "trajectory_final.txt", timestamps, poses, finite)

    keyframe_indices = np.clip(np.rint(keyframe_tstamps).astype(int), 0, len(selected) - 1)
    write_trajectory(
        cli.output / "keyframe_trajectory.txt",
        timestamps[keyframe_indices],
        poses[keyframe_indices],
        finite[keyframe_indices],
    )

    metadata.update({
        "status": "completed",
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "initialization_seconds": initialization_seconds,
        "tracking_seconds": float(np.sum(track_ms) / 1000.0),
        "termination_and_filling_seconds": termination_seconds,
        "wall_seconds": wall_seconds,
        "end_to_end_fps_excluding_initialization": len(selected) / max(wall_seconds - initialization_seconds, 1e-12),
        "finite_output_poses": int(np.count_nonzero(finite)),
        "keyframes": int(keyframe_count),
    })
    (cli.output / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    subt_benchmark.evaluate(
        cli.output, dataset, gt_frame, cli.association_tolerance
    )
    print(json.dumps({
        "sequence": cli.sequence,
        "output": str(cli.output),
        "frames": len(selected),
        "keyframes": int(keyframe_count),
        "wall_seconds": wall_seconds,
    }))


if __name__ == "__main__":
    main()
