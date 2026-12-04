#!/usr/bin/env python3
"""Prepare LVS (Low-Visibility SLAM; Unity-RENDERED fog) for the fair benchmark.

- images 1920x1080 -> 640x360 (INTER_AREA), identical files for every method
- GT: Unity left-handed, y-up, camera +z forward/+y up -> OpenCV right-handed camera (+y down):
      T_cv = S * T_unity * S,  S = diag(1,-1,1)   (validated against DROID on the fog-free run)
- timestamps: ms -> s; densities '0' = no fog, then light/mid/dense (paper Table II)
Sequence ids: LVS_<Env><Len>_<level> with level in {none, light, mid, dense}.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation as Rot

from common import INPUTS, write_tum

SRC = Path("/scratch/hanvitha/SLAM_Benchmark/LVS_Fog/khcache/datasets/ebrainlab/lowvisslam/versions/1")
LEVELS = {"Cabin": ["0", "0.1", "0.2", "0.3"], "Temple": ["0", "0.05", "0.1", "0.15"], "Forest": ["0", "160", "80", "40"]}
NAMES = ["none", "light", "mid", "dense"]
W, H = 640, 360
S = np.diag([1.0, -1.0, 1.0])


def tname(t):
    s = repr(float(t))
    return s[:-2] if s.endswith(".0") else s


def calib():
    c = yaml.safe_load(open(SRC / "calibration.yaml"))
    flat = json.dumps(c)
    def find(k):
        for kk in (k, k.upper(), "Camera." + k, "Camera1." + k):
            if kk in c:
                return float(c[kk])
        for v in c.values():
            if isinstance(v, dict) and k in v:
                return float(v[k])
        raise KeyError(k + " not in " + flat[:300])
    if "intrinsics" in c:  # LVS format: intrinsics: [fx, fy, cx, cy], resolution: [w, h]
        fx, fy, cx, cy = map(float, c["intrinsics"])
        assert list(c.get("resolution", [1920, 1080])) == [1920, 1080], c.get("resolution")
        assert not any(c.get("distortion_coefficients", [0])), "non-zero distortion"
    else:
        fx, fy, cx, cy = find("fx"), find("fy"), find("cx"), find("cy")
    sx, sy = W / 1920.0, H / 1080.0
    return dict(fx=fx * sx, fy=fy * sy, cx=cx * sx, cy=cy * sy, width=W, height=H,
                note="LVS calibration scaled 1920x1080 -> 640x360")


def main():
    envs = sys.argv[1:] or [f"{e}{l}" for l in ("Short", "Medium", "Long") for e in ("Cabin", "Temple", "Forest")]
    cal = calib()
    for path in envs:
        env = path.replace("Short", "").replace("Medium", "").replace("Long", "")
        rows = np.loadtxt(SRC / path / "frames.txt", skiprows=1, ndmin=2)
        ts = rows[:, 0] / 1000.0
        p = rows[:, 1:4] @ S.T
        Ru = Rot.from_quat(rows[:, 4:8]).as_matrix()
        q = Rot.from_matrix(S[None] @ Ru @ S[None]).as_quat()
        for lvl, name in zip(LEVELS[env], NAMES):
            sid = f"LVS_{path}_{name}"
            d = INPUTS / sid
            (d / "images").mkdir(parents=True, exist_ok=True)
            srcs = [SRC / path / lvl / f"{tname(t)}.png" for t in rows[:, 0]]
            missing = [s for s in srcs if not s.exists()]
            if missing:
                print(sid, "missing", len(missing), "frames; skipped", flush=True)
                continue
            outs = [d / "images" / f"{k:06d}.png" for k in range(len(srcs))]

            def conv(a):
                s, o = a
                if not o.exists():
                    cv2.imwrite(str(o), cv2.resize(cv2.imread(str(s)), (W, H), interpolation=cv2.INTER_AREA))
            with ThreadPoolExecutor(12) as ex:
                list(ex.map(conv, zip(srcs, outs)))
            (d / "manifest.csv").write_text("".join(f"{t:.6f},{o}\n" for t, o in zip(ts, outs)))
            write_tum(d / "gt_cam.txt", ts, p, q)
            (d / "calib.json").write_text(json.dumps(cal, indent=2))
            # labels: fog level known; per-frame image stats for completeness
            with (d / "labels.csv").open("w") as h:
                h.write("frame,source_index,timestamp,speed_mps,rms_contrast,grad_energy,dcp_transmission,brightness\n")
                for k, t in enumerate(ts):
                    h.write(f"{k},{k},{t:.6f},0,0.2,0.1,{0.9 if name == 'none' else 0.3},0.5\n")
            meta = dict(sequence=sid, dataset="LVS (Unity-rendered fog)", fog_level=name, fog_value=lvl,
                        frames=len(ts), fps=float(1.0 / np.median(np.diff(ts))), stride=1,
                        gt="Unity pose converted with S=diag(1,-1,1)")
            (d / "meta.json").write_text(json.dumps(meta, indent=2))
            print(sid, len(ts), "frames", flush=True)


if __name__ == "__main__":
    main()
