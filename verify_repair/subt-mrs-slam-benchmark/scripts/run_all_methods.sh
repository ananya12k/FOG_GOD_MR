#!/usr/bin/env bash
set -euo pipefail

# Usage: scripts/run_all_methods.sh FlashLight
# Run the three commands independently on different GPUs/nodes if desired.
sequence=${1:?Usage: scripts/run_all_methods.sh <sequence>}
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
results=${BENCHMARK_RESULTS_ROOT:-"$root/results"}

python "$root/runners/orb_slam3/benchmark.py" --sequence "$sequence"
python "$root/runners/rover_slam/benchmark.py" --sequence "$sequence"
CUDA_VISIBLE_DEVICES=${DROID_GPU:-0} python "$root/runners/droid_slam/run_subt.py" \
  --sequence "$sequence" \
  --output "$results/DROID_SLAM_Results/$sequence/run_01"
python "$root/metrics/visualize_benchmark.py"
