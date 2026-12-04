"""Shared definitions for the fair smoke/fog SLAM benchmark.

Every method consumes the *same* preprocessed image files listed in one
manifest per sequence, so input resolution, rectification, cropping, frame
rate and the evaluated frame set are identical across methods.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp

BENCH = Path("/scratch/hanvitha/SLAM_Benchmark")
FAIR = BENCH / "fair_benchmark"
INPUTS = FAIR / "inputs"
RESULTS = FAIR / "results"


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(re.sub(r"^%YAML[^\n]*\n", "", path.read_text())) or {}


def mei_to_pinhole_maps(intr: dict, width: int, height: int, f: float = 320.0):
    """Identical to the original harness rectifier (virtual pinhole, f=320)."""
    xi = float(intr["mirror_parameters"]["xi"])
    d = intr["distortion_parameters"]
    p = intr["projection_parameters"]
    k1, k2 = float(d.get("k1", 0)), float(d.get("k2", 0))
    p1, p2 = float(d.get("p1", 0)), float(d.get("p2", 0))
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    x = (u - width / 2.0) / f
    y = (v - height / 2.0) / f
    n = np.sqrt(x * x + y * y + 1.0)
    x, y = x / (1.0 + xi * n), y / (1.0 + xi * n)
    r2 = x * x + y * y
    rad = 1.0 + k1 * r2 + k2 * r2 * r2
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return ((p["gamma1"] * xd + p["u0"]).astype(np.float32),
            (p["gamma2"] * yd + p["v0"]).astype(np.float32))


@dataclass
class SeqInput:
    """A prepared sequence: everything a method or evaluator needs."""
    seq_id: str
    root: Path
    timestamps: np.ndarray
    images: list
    calib: dict
    meta: dict = field(default_factory=dict)

    @staticmethod
    def load(seq_id: str) -> "SeqInput":
        root = INPUTS / seq_id
        rows = [l.strip().split(",") for l in (root / "manifest.csv").read_text().splitlines() if l.strip()]
        ts = np.array([float(r[0]) for r in rows])
        calib = json.loads((root / "calib.json").read_text())
        meta = json.loads((root / "meta.json").read_text()) if (root / "meta.json").exists() else {}
        return SeqInput(seq_id, root, ts, [r[1] for r in rows], calib, meta)

    def gt(self):
        """Ground-truth camera poses at the manifest timestamps (TUM: t xyz qxyzw)."""
        path = self.root / "gt_cam.txt"
        if not path.exists():
            return None
        return np.loadtxt(path, ndmin=2)

    def labels(self):
        import pandas as pd
        path = self.root / "labels.csv"
        return pd.read_csv(path) if path.exists() else None


def interpolate_poses(src_t, src_xyz, src_q, query_t, max_gap=0.1):
    """Linear/slerp interpolate a dense GT trajectory at query times.

    Returns (valid_mask, xyz, quat). A query is valid only when it lies inside
    the GT time span and its bracketing GT samples are at most max_gap apart.
    """
    order = np.argsort(src_t)
    src_t, src_xyz, src_q = src_t[order], src_xyz[order], src_q[order]
    j = np.searchsorted(src_t, query_t)
    valid = (j > 0) & (j < len(src_t))
    jj = np.clip(j, 1, len(src_t) - 1)
    gap = src_t[jj] - src_t[jj - 1]
    valid &= gap <= max_gap
    xyz = np.full((len(query_t), 3), np.nan)
    quat = np.full((len(query_t), 4), np.nan)
    if valid.any():
        rot = Rotation.from_quat(src_q)
        slerp = Slerp(src_t, rot)
        qt = np.clip(query_t[valid], src_t[0], src_t[-1])
        quat[valid] = slerp(qt).as_quat()
        for k in range(3):
            xyz[valid, k] = np.interp(qt, src_t, src_xyz[:, k])
    return valid, xyz, quat


def write_tum(path: Path, t, xyz, quat, header=True):
    with path.open("w") as h:
        if header:
            h.write("# timestamp tx ty tz qx qy qz qw\n")
        for a, b, c in zip(t, xyz, quat):
            h.write(f"{a:.9f} " + " ".join(f"{v:.9f}" for v in b) + " " + " ".join(f"{v:.9f}" for v in c) + "\n")


def read_tum(path: Path):
    if not path.exists() or path.stat().st_size == 0:
        return np.empty(0), np.empty((0, 3)), np.empty((0, 4))
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            vals = [float(x) for x in line.split()]
        except ValueError:
            continue
        if len(vals) >= 8 and np.all(np.isfinite(vals[:8])):
            rows.append(vals[:8])
    if not rows:
        return np.empty(0), np.empty((0, 3)), np.empty((0, 4))
    a = np.asarray(rows)
    return a[:, 0], a[:, 1:4], a[:, 4:8]
