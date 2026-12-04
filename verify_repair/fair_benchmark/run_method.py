#!/usr/bin/env python3
"""Run ORB-SLAM3 / Rover-SLAM / DROID-SLAM (or Rover with a custom feature ONNX)
on a prepared sequence. All methods read the identical manifest."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from common import BENCH, RESULTS, SeqInput

ORB = BENCH / "ORB_SLAM3"
ROVER = BENCH / "Rover-SLAM"
ROVER_TG = BENCH / "Rover-SLAM-TG"   # rebuilt copy with trust-gated SLAM changes
DEPS = BENCH / "deps"
GENHAND = "/home2/hanvitha.mukkamala/miniconda3/envs/genhand/lib/python3.10/site-packages/nvidia"
ROVER_LIBS = ["/data3/u22/cuda-11.8/targets/x86_64-linux/lib", str(DEPS / "opencv-3.4.9/lib"), str(DEPS / "onnxruntime/onnxruntime-linux-x64-gpu-1.16.3/lib"),
              f"{GENHAND}/cublas/lib", f"{GENHAND}/cuda_runtime/lib", f"{GENHAND}/cudnn/lib",
              "/home2/hanvitha.mukkamala/miniconda3/envs/smai/lib/python3.11/site-packages/nvidia/cufft/lib",
              str(DEPS / "install/lib"), str(DEPS / "install/lib64")]


def settings(seq: SeqInput, rover: bool) -> str:
    c = seq.calib
    fps = int(round(seq.meta.get("fps", 10)))
    L = ["%YAML:1.0", 'File.version: "1.0"', 'Camera.type: "PinHole"',
         f"Camera1.fx: {c['fx']}", f"Camera1.fy: {c['fy']}", f"Camera1.cx: {c['cx']}", f"Camera1.cy: {c['cy']}",
         "Camera1.k1: 0.0", "Camera1.k2: 0.0", "Camera1.p1: 0.0", "Camera1.p2: 0.0", "Camera1.k3: 0.0",
         f"Camera.fps: {fps}", "Camera.RGB: 1", f"Camera.width: {c['width']}", f"Camera.height: {c['height']}"]
    if rover:  # Rover-SLAM defaults from the original harness
        s = min(1.0, 480.0 / max(c["width"], c["height"]))
        L += [f"Camera.newWidth: {int(round(c['width'] * s))}", f"Camera.newHeight: {int(round(c['height'] * s))}",
              "loopClosing: 1", "ORBextractor.nFeatures: 1000", "ORBextractor.scaleFactor: 1.2",
              "ORBextractor.nLevels: 1", "ORBextractor.iniThFAST: 20", "ORBextractor.minThFAST: 7"]
    else:
        L += ["ORBextractor.nFeatures: 1000", "ORBextractor.scaleFactor: 1.2", "ORBextractor.nLevels: 8",
              "ORBextractor.iniThFAST: 20", "ORBextractor.minThFAST: 7"]
    L += ["Benchmark.RectifyMEI: 0", f"Benchmark.SourceWidth: {c['width']}", f"Benchmark.SourceHeight: {c['height']}",
          "Viewer.KeyFrameSize: 0.05", "Viewer.KeyFrameLineWidth: 1.0", "Viewer.GraphLineWidth: 0.9",
          "Viewer.PointSize: 2.0", "Viewer.CameraSize: 0.08", "Viewer.CameraLineWidth: 3.0",
          "Viewer.ViewpointX: 0.0", "Viewer.ViewpointY: -0.7", "Viewer.ViewpointZ: -1.8", "Viewer.ViewpointF: 500.0", ""]
    return "\n".join(L)


def run_feature_slam(method, seq, out, timeout, onnx_dir=None):
    rover = method != "orb"
    (out / "config.yaml").write_text(settings(seq, rover))
    shutil.copy(seq.root / "manifest.csv", out / "manifest.csv")
    env = os.environ.copy()
    if rover:
        root = ROVER_TG if os.environ.get("ROVER_TG") else ROVER
        exe = root / "Examples/Benchmark/rover_slam_benchmark"
        voc = Path(os.environ.get("ROVER_VOC", ROVER / "Vocabulary/voc_binary_tartan_8u_6.yml.gz"))
        libs = ROVER_LIBS
        cwd = ROVER
        if onnx_dir:  # custom feature network: cwd holds onnxmodel/{superpoint,lightglue_sim}.onnx
            cwd = Path(onnx_dir)
    else:
        exe = ORB / "Examples/Benchmark/orb_slam3_benchmark"
        voc = ORB / "Vocabulary/ORBvoc.txt"
        libs = [str(DEPS / "install/lib"), str(DEPS / "install/lib64")]
        cwd = ORB
    env["LD_LIBRARY_PATH"] = ":".join(libs + [env.get("LD_LIBRARY_PATH", "")]).rstrip(":")
    cmd = [str(exe), "--vocabulary", str(voc), "--settings", str(out / "config.yaml"), "--manifest",
           str(out / "manifest.csv"), "--output", str(out), "--playback", "offline", "--start-frame", "0"]
    t0 = time.perf_counter()
    status = "completed"
    with (out / "console.log").open("w") as log:
        try:
            r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=cwd, timeout=timeout)
            if r.returncode:
                status = f"failed_rc{r.returncode}"
        except subprocess.TimeoutExpired:
            status = "timed_out"
    return status, time.perf_counter() - t0


def run_droid(seq, out, timeout, gpu):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    cmd = [str(BENCH / "envs/droid/bin/python"), str(Path(__file__).parent / "droid_runner.py"),
           "--seq", seq.seq_id, "--out", str(out)]
    t0 = time.perf_counter()
    status = "completed"
    with (out / "console.log").open("w") as log:
        try:
            r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, timeout=timeout)
            if r.returncode:
                status = f"failed_rc{r.returncode}"
        except subprocess.TimeoutExpired:
            status = "timed_out"
    return status, time.perf_counter() - t0


LOCKDIR = Path("/scratch/hanvitha/SLAM_Benchmark/fair_benchmark/.locks")


def acquire_slots(n_needed: int):
    """Memory guard (job cgroup = 60 GB; a stride-1 Rover run can reach ~19 GB):
    feature-SLAM runs share 3 slots; stride-1 runs take all."""
    import fcntl
    LOCKDIR.mkdir(exist_ok=True)
    held = []
    if n_needed == 3:  # ordered blocking acquisition -> no deadlock between two stride-1 runs
        for k in range(3):
            f = open(LOCKDIR / f"slot{k}", "w")
            fcntl.flock(f, fcntl.LOCK_EX)
            held.append((f, k))
        return held
    while not held:
        for k in range(3):
            f = open(LOCKDIR / f"slot{k}", "w")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                held.append((f, k))
                break
            except BlockingIOError:
                f.close()
        if not held:
            time.sleep(5)
    return held


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, help="orb | rover | droid | <name> (custom onnx, needs --onnx-dir)")
    ap.add_argument("--seq", required=True)
    ap.add_argument("--run", type=int, default=1)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--onnx-dir")
    ap.add_argument("--timeout-factor", type=float, default=4.0,
                    help="wall-clock limit = factor x sequence duration (same rule for every method)")
    a = ap.parse_args()
    seq = SeqInput.load(a.seq)
    out = RESULTS / a.seq / a.method / f"run_{a.run:02d}"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    duration = float(seq.timestamps[-1] - seq.timestamps[0])
    timeout = max(600.0, a.timeout_factor * duration)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    if a.method == "droid" or a.method.startswith("droid_"):
        status, wall = run_droid(seq, out, timeout, a.gpu)
    else:
        slots = acquire_slots(3 if seq.meta.get("stride") == 1 else 1)
        status, wall = run_feature_slam(a.method, seq, out, timeout, a.onnx_dir)
        for f, _ in slots:
            f.close()
    meta = dict(method=a.method, seq=a.seq, run=a.run, status=status, wall_seconds=wall, timeout_s=timeout,
                binary="Rover-SLAM-TG" if os.environ.get("ROVER_TG") else "original",
                droid_root=os.environ.get("DROID_ROOT", "original"),
                vocabulary=os.environ.get("ROVER_VOC", "default"),
                tg={k: v for k, v in os.environ.items() if k.startswith("TG_")},
                frames=len(seq.timestamps), gpu=a.gpu, onnx_dir=a.onnx_dir,
                finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
