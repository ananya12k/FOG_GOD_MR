#!/usr/bin/env python3
"""Create qualitative, method-overlaid trajectory and tracking visualizations."""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import cv2

ROOT = Path(os.environ.get("BENCHMARK_ROOT", Path(__file__).resolve().parents[1])).resolve()
RESULTS_ROOT = Path(os.environ.get("BENCHMARK_RESULTS_ROOT", ROOT / "results")).resolve()
OUT = Path(os.environ.get("BENCHMARK_VISUALIZATION_ROOT", ROOT / "Benchmark_Visualizations")) / "slam_method_outputs"
sys.path.insert(0, str(ROOT / "runners" / "orb_slam3")) 
import benchmark as core  # noqa: E402

SEQUENCES_WITH_GT = ("Multi_Floor", "Long_Corridor", "SmokeRoom", "Endofworld")
METHODS = {
    "ORB-SLAM3": ("ORB_SLAM3_Results", {"Multi_Floor": "run_02"}, "#4472C4"),
    "DROID-SLAM": ("DROID_SLAM_Results", {}, "#ED7D31"),
    "Rover-SLAM": ("ROVER_SLAM_Results", {}, "#70AD47"),
}


def run_dir(method: str, sequence: str) -> Path:
    root, overrides, _ = METHODS[method]
    return RESULTS_ROOT / root / sequence / overrides.get(sequence, "run_01")


def load_aligned(method: str, sequence: str):
    run = run_dir(method, sequence)
    metrics_file = run / "metrics.json"
    if not metrics_file.exists():
        return None
    metrics = json.loads(metrics_file.read_text())
    if metrics.get("partial_run") or not metrics.get("trajectory", {}).get("available"):
        return None
    trajectory_file = run / "trajectory_final.txt"
    if not trajectory_file.exists():
        trajectory_file = run / "trajectory_online.txt"
    ts, xyz, quat = core.load_trajectory(trajectory_file)
    dataset = core.discover(sequence)
    frame = json.loads((run / "run_metadata.json").read_text()).get("ground_truth_frame", "camera")
    gt_t, gt_xyz, _ = core.parse_ground_truth(dataset.ground_truth, frame, dataset.extrinsics)
    pairs = core.associate(ts, gt_t, 0.03)
    if len(pairs) < 3:
        return None
    pi, gi = pairs.T
    scale, rotation, translation = core.umeyama(xyz[pi], gt_xyz[gi])
    aligned, _ = core.transform_poses(xyz, quat, scale, rotation, translation)
    return aligned, gt_xyz, metrics


def trajectories():
    for sequence in SEQUENCES_WITH_GT:
        fig, ax = plt.subplots(figsize=(8.5, 7))
        gt_plotted = False
        present = []
        for method, (_, _, color) in METHODS.items():
            loaded = load_aligned(method, sequence)
            if loaded is None:
                continue
            pred, gt, _ = loaded
            if not gt_plotted:
                ax.plot(gt[:, 0], gt[:, 1], color="#222222", lw=2.6, label="Ground truth")
                gt_plotted = True
            ax.plot(pred[:, 0], pred[:, 1], color=color, lw=1.2, alpha=.9, label=method)
            present.append(method)
        ax.set_title(f"{sequence}: independently aligned SLAM trajectories")
        ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
        ax.axis("equal"); ax.grid(alpha=.25); ax.legend()
        if "Rover-SLAM" not in present and sequence == "SmokeRoom":
            ax.text(.02, .02, "Rover-SLAM omitted: full run did not complete", transform=ax.transAxes,
                    va="bottom", fontsize=9, bbox={"facecolor": "white", "alpha": .85, "edgecolor": "#999"})
        fig.tight_layout()
        fig.savefig(OUT / f"trajectory_overlay_{sequence}.png", dpi=180)
        plt.close(fig)


def ground_truth_dominant_figure():
    """Publication-style overlay with ground truth visually dominant."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 13))
    for ax, sequence in zip(axes.flat, SEQUENCES_WITH_GT):
        loaded_methods = []
        ground_truth = None
        for method, (_, _, color) in METHODS.items():
            loaded = load_aligned(method, sequence)
            if loaded is None:
                continue
            pred, gt, metrics = loaded
            loaded_methods.append((method, pred, color, metrics))
            ground_truth = gt
        for method, pred, color, metrics in loaded_methods:
            ate = (metrics.get("trajectory", {}).get("ate_m") or {}).get("rmse")
            label = method + (f"  ({ate:.2f} m ATE)" if ate is not None else "")
            ax.plot(pred[:, 0], pred[:, 1], color=color, lw=1.1, alpha=.70, linestyle="--", label=label, zorder=2)
        if ground_truth is not None:
            ax.plot(ground_truth[:, 0], ground_truth[:, 1], color="white", lw=6.4, zorder=4)
            ax.plot(ground_truth[:, 0], ground_truth[:, 1], color="#111111", lw=3.4, label="Ground truth", zorder=5)
            ax.scatter(ground_truth[0, 0], ground_truth[0, 1], s=90, marker="o", c="#111111", edgecolor="white", linewidth=1.5, zorder=6, label="Start")
            ax.scatter(ground_truth[-1, 0], ground_truth[-1, 1], s=110, marker="X", c="#111111", edgecolor="white", linewidth=1.2, zorder=6, label="End")
        ax.set_title(sequence.replace("_", " "), loc="left", fontweight="bold", fontsize=15)
        ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.axis("equal")
        ax.grid(color="#D9D9D9", linewidth=.6, alpha=.65); ax.set_facecolor("#FAFAFA")
        ax.legend(loc="best", fontsize=8, frameon=True, framealpha=.94)
        if sequence == "SmokeRoom":
            ax.text(.02, .02, "Rover-SLAM omitted: full run did not complete", transform=ax.transAxes, fontsize=8.5, bbox={"facecolor": "white", "edgecolor": "#999", "alpha": .94})
    fig.suptitle("SLAM Trajectories Against Ground Truth", fontsize=21, fontweight="bold", y=.98)
    fig.text(.5, .948, "Ground truth is emphasized; estimates are independently Sim(3)-aligned for shape and drift comparison.", ha="center", fontsize=10, color="#555555")
    fig.tight_layout(rect=(0, 0, 1, .93))
    fig.savefig(OUT / "ground_truth_dominant_trajectory_comparison.png", dpi=220, facecolor="white")
    plt.close(fig)

def video_samples_overview():
    """Representative raw frames from every benchmark video."""
    sequences = ("Multi_Floor", "Long_Corridor", "BlockLiDAR", "BlockVisual", "SmokeRoom", "OutdoorNight", "FlashLight", "Endofworld")
    positions = ((0.05, "Early"), (0.50, "Middle"), (0.95, "Late"))
    fig, axes = plt.subplots(len(sequences), len(positions), figsize=(12, 22))
    for row, sequence in enumerate(sequences):
        dataset = core.discover(sequence)
        for column, (fraction, stage) in enumerate(positions):
            index = min(len(dataset.images) - 1, round(fraction * (len(dataset.images) - 1)))
            image = cv2.imread(str(dataset.images[index]), cv2.IMREAD_COLOR)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            ax = axes[row, column]
            ax.imshow(image); ax.axis("off")
            if row == 0: ax.set_title(stage, fontsize=13, fontweight="bold")
            if column == 0: ax.set_ylabel(sequence.replace("_", " "), fontsize=12, fontweight="bold", rotation=0, ha="right", va="center", labelpad=65)
            ax.text(.01, .02, f"frame {index:,}", transform=ax.transAxes, color="white", fontsize=8, bbox={"facecolor": "black", "alpha": .60, "edgecolor": "none", "pad": 2})
    fig.suptitle("Representative camera frames from every benchmark video", fontsize=19, fontweight="bold", y=.995)
    fig.text(.5, .982, "Early / middle / late samples; SLAM methods are evaluated on the complete available frame stream.", ha="center", fontsize=10, color="#555555")
    fig.tight_layout(rect=(.08, 0, 1, .975))
    fig.savefig(OUT / "all_video_samples_overview.png", dpi=180, facecolor="white")
    plt.close(fig)

def tracking_timelines():
    sequences = ("Multi_Floor", "Long_Corridor", "BlockLiDAR", "BlockVisual", "SmokeRoom", "OutdoorNight", "FlashLight", "Endofworld")
    fig, axes = plt.subplots(len(sequences), 1, figsize=(13, 12), sharex=False)
    for ax, sequence in zip(axes, sequences):
        for idx, (method, (_, _, color)) in enumerate(METHODS.items()):
            run = run_dir(method, sequence)
            stats = run / "frame_stats.csv"
            if not stats.exists():
                continue
            rows = [r for r in csv.DictReader(stats.open()) if r.get("tracking_succeeded") not in (None, "")]
            if not rows:
                continue
            success = np.asarray([r["tracking_succeeded"].lower() in ("1", "true") for r in rows])
            x = np.linspace(0, 100, len(success))
            ax.scatter(x[success], np.full(success.sum(), idx), s=.5, color=color, marker="|", linewidths=.7)
            ax.scatter(x[~success], np.full((~success).sum(), idx), s=.5, color="#D62728", marker="|", linewidths=.7)
        ax.set_yticks(range(3), METHODS.keys(), fontsize=8)
        ax.set_ylabel(sequence, rotation=0, labelpad=55, va="center", fontsize=9)
        ax.set_xlim(0, 100); ax.grid(axis="x", alpha=.2)
    axes[-1].set_xlabel("Sequence progress [%]  |  method color = tracked/finite pose, red = no pose/lost")
    fig.suptitle("Tracking timeline by SLAM method", y=.998, fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "tracking_timelines_by_method.png", dpi=180)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    trajectories()
    ground_truth_dominant_figure()
    video_samples_overview()
    tracking_timelines()
    (OUT / "README.md").write_text(
        "# SLAM-output visualizations\n\n"
        "Trajectory overlays use a separate Sim(3) alignment of each method to the same ground truth. "
        "They show geometric trajectory shape and drift, not absolute unaligned localization.\n\n"
        "The tracking timeline uses method color for tracked/finite-pose frames and red for lost/no-pose frames. "
        "DROID reports finite output poses rather than an ORB-style native tracking state.\n"
    )


if __name__ == "__main__":
    main()
