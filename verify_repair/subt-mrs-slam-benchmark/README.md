# SubT-MRS SLAM Benchmark

Reproducible monocular benchmark harness for ORB-SLAM3, DROID-SLAM, and Rover-SLAM on the SubT-MRS adverse-visibility sequences.

This repository contains the benchmark harness only. Clone the upstream SLAM repositories and obtain their checkpoints and vocabulary files separately; do not commit datasets, checkpoints, build artifacts, or benchmark outputs.

## What is included

- `runners/orb_slam3/benchmark.py`: full ORB-SLAM3 runner, calibration discovery, MEI rectification, metrics, and per-run plots.
- `runners/rover_slam/benchmark.py`: equivalent Rover-SLAM runner.
- `runners/droid_slam/run_subt.py`: DROID-SLAM runner with MEI rectification and optional filtered dense-map export.
- `metrics/visualize_benchmark.py`: cross-method CSV and comparison figures.
- `metrics/visualize_slam_outputs.py`: trajectory and sample-frame output visualizations.
- `cpp/`: custom offline ORB/Rover benchmark wrappers.
- `patches/`: optional map-export interface patches for the wrappers.

## Quick start

```bash
# Clone this repository and the three upstream projects.
git clone <this-repository-url> subt-mrs-slam-benchmark
cd subt-mrs-slam-benchmark
mkdir -p third_party data results
# Place clones at third_party/ORB_SLAM3, third_party/Rover-SLAM, and third_party/DROID-SLAM.

python -m venv .venv
source .venv/bin/activate
pip install -r requirements/benchmark.txt

export SUBT_MRS_DATA_ROOT="$PWD/data"
export BENCHMARK_RESULTS_ROOT="$PWD/results"
export ORB_SLAM3_ROOT="$PWD/third_party/ORB_SLAM3"
export ROVER_SLAM_ROOT="$PWD/third_party/Rover-SLAM"
export DROID_SLAM_ROOT="$PWD/third_party/DROID-SLAM"
```

Build the ORB/Rover offline wrappers as described in [docs/SETUP.md](docs/SETUP.md). Then run a method on one sequence:

```bash
python runners/orb_slam3/benchmark.py --sequence FlashLight
python runners/rover_slam/benchmark.py --sequence FlashLight
CUDA_VISIBLE_DEVICES=0 python runners/droid_slam/run_subt.py \
  --sequence FlashLight --output results/DROID_SLAM_Results/FlashLight/run_01
python metrics/visualize_benchmark.py
```

See [docs/DATASET_LAYOUT.md](docs/DATASET_LAYOUT.md), [docs/METRICS.md](docs/METRICS.md), and [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md) before publishing results.

## Important comparability notes

Seven SubT-MRS RGB streams use MEI fisheye/omnidirectional cameras. All methods receive the same virtual-pinhole rectification. Endofworld is pinhole. DROID finite-pose coverage is not the same state machine as ORB/Rover native tracking success. ATE is reported only where an independently usable ground-truth trajectory exists.
