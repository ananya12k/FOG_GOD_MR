#!/usr/bin/env python3
"""Build cross-method figures from the completed SLAM benchmark metrics."""
from __future__ import annotations

import csv
import os
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(os.environ.get("BENCHMARK_ROOT", Path(__file__).resolve().parents[1])).resolve()
RESULTS_ROOT = Path(os.environ.get("BENCHMARK_RESULTS_ROOT", ROOT / "results")).resolve()
OUT = Path(os.environ.get("BENCHMARK_VISUALIZATION_ROOT", ROOT / "Benchmark_Visualizations"))

SEQUENCES = ["Multi_Floor", "Long_Corridor", "BlockLiDAR", "BlockVisual",
             "SmokeRoom", "OutdoorNight", "FlashLight", "Endofworld"]
METHODS = {
    "ORB-SLAM3": ("ORB_SLAM3_Results", {"Multi_Floor": "run_02"}),
    "DROID-SLAM": ("DROID_SLAM_Results", {}),
    "Rover-SLAM": ("ROVER_SLAM_Results", {}),
}
COLORS = {"ORB-SLAM3": "#4472C4", "DROID-SLAM": "#ED7D31", "Rover-SLAM": "#70AD47"}


def metric_path(method: str, sequence: str) -> Path:
    root, overrides = METHODS[method]
    return RESULTS_ROOT / root / sequence / overrides.get(sequence, "run_01") / "metrics.json"


def load_rows():
    rows = []
    for method in METHODS:
        for sequence in SEQUENCES:
            path = metric_path(method, sequence)
            if not path.exists():
                continue
            data = json.loads(path.read_text())
            tracking = data.get("tracking", {})
            trajectory = data.get("trajectory", {})
            partial = bool(data.get("partial_run", False))
            ate = (trajectory.get("ate_m") or {}).get("rmse") if trajectory.get("available") else None
            rows.append({
                "method": method, "sequence": sequence, "partial_run": partial,
                "run_status": data.get("run_status", "completed"),
                "ate_rmse_m": ate,
                "tracking_success_percent": 100 * tracking.get("tracking_success_rate", np.nan),
                "lost_frames": tracking.get("lost_or_untracked_frames"),
                "processing_fps": tracking.get("processing_fps", np.nan),
                "ground_truth_available": bool(trajectory.get("available")),
            })
    return rows


def grouped(rows, key, title, ylabel, name, log=False, percent=False):
    fig, ax = plt.subplots(figsize=(14, 6.5))
    x = np.arange(len(SEQUENCES))
    width = 0.23
    for i, method in enumerate(METHODS):
        values = []
        for sequence in SEQUENCES:
            row = next((r for r in rows if r["method"] == method and r["sequence"] == sequence), None)
            value = row.get(key, np.nan) if row and not row["partial_run"] else np.nan
            values.append(value)
        bars = ax.bar(x + (i - 1) * width, values, width, label=method, color=COLORS[method])
        for bar, value in zip(bars, values):
            if np.isfinite(value):
                text = f"{value:.0f}%" if percent else f"{value:.1f}"
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(), text, ha="center", va="bottom", fontsize=7, rotation=90)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x, SEQUENCES, rotation=25, ha="right")
    ax.grid(axis="y", alpha=.25)
    if percent: ax.set_ylim(0, 112)
    if log: ax.set_yscale("log")
    ax.legend(ncol=3, loc="upper center")
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=180)
    plt.close(fig)


def ate(rows):
    sequences = [s for s in SEQUENCES if any(r["sequence"] == s and r["ate_rmse_m"] is not None and not r["partial_run"] for r in rows)]
    fig, ax = plt.subplots(figsize=(11, 6.5))
    x = np.arange(len(sequences)); width = .23
    for i, method in enumerate(METHODS):
        values = []
        for sequence in sequences:
            row = next((r for r in rows if r["method"] == method and r["sequence"] == sequence), None)
            values.append(row["ate_rmse_m"] if row and not row["partial_run"] and row["ate_rmse_m"] is not None else np.nan)
        ax.bar(x + (i - 1)*width, values, width, label=method, color=COLORS[method])
    ax.set_yscale("log")
    ax.set_title("Sim(3)-aligned ATE RMSE (only sequences with independent ground truth)")
    ax.set_ylabel("ATE RMSE [m], logarithmic scale")
    ax.set_xticks(x, sequences, rotation=20, ha="right")
    ax.grid(axis="y", alpha=.25, which="both")
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(OUT / "ate_rmse_comparison.png", dpi=180)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    rows = load_rows()
    with (OUT / "benchmark_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    grouped(rows, "tracking_success_percent", "Full-video tracking / finite-pose coverage", "Coverage [%]", "tracking_coverage_comparison.png", percent=True)
    grouped(rows, "processing_fps", "Processing speed", "Processing FPS", "processing_fps_comparison.png")
    ate(rows)
    (OUT / "README.md").write_text(
        "# Benchmark visualizations\n\n"
        "- `tracking_coverage_comparison.png`: ORB/Rover native tracking success; DROID finite-pose coverage.\n"
        "- `processing_fps_comparison.png`: measured processing FPS. DROID uses stride 3; ORB/Rover use every frame.\n"
        "- `ate_rmse_comparison.png`: Sim(3)-aligned ATE only where independent ground truth is available.\n"
        "- Rover SmokeRoom is excluded while its full run remains incomplete.\n"
    )


if __name__ == "__main__":
    main()
