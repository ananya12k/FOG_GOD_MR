# Setup and build

## 1. Clone dependencies

```bash
mkdir -p third_party
# Clone the official ORB-SLAM3, Rover-SLAM, and DROID-SLAM repositories here.
```

Set the paths explicitly if your layout differs:

```bash
export ORB_SLAM3_ROOT=/path/to/ORB_SLAM3
export ROVER_SLAM_ROOT=/path/to/Rover-SLAM
export DROID_SLAM_ROOT=/path/to/DROID-SLAM
export SUBT_MRS_DATA_ROOT=/path/to/subt-mrs-data
export BENCHMARK_RESULTS_ROOT=$PWD/results
```

## 2. Build ORB-SLAM3 and Rover-SLAM wrappers

Copy `cpp/orb_slam3_benchmark.cc` and `cpp/rover_slam_benchmark.cc` into the corresponding upstream `Examples/Benchmark/` directory. Add this fragment once to the end of each upstream `CMakeLists.txt`, substituting the target and source names:

```cmake
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/Examples/Benchmark)
add_executable(<benchmark_target> Examples/Benchmark/<benchmark_source>.cc)
target_link_libraries(<benchmark_target> ${PROJECT_NAME})
```

Use `orb_slam3_benchmark` / `orb_slam3_benchmark.cc` for ORB-SLAM3 and `rover_slam_benchmark` / `rover_slam_benchmark.cc` for Rover-SLAM. Then configure and build each upstream project normally, for example:

```bash
cmake -S "$ORB_SLAM3_ROOT" -B "$ORB_SLAM3_ROOT/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$ORB_SLAM3_ROOT/build" --target orb_slam3_benchmark -j2
```

The wrappers record frame-level statistics and trajectory files. To enable their optional sparse-map export flag, apply the matching patch in `patches/` before building.

## 3. DROID-SLAM checkpoint

Put the official DROID checkpoint at `$DROID_SLAM_ROOT/droid.pth` or adapt `runners/droid_slam/run_subt.py`. Install DROID dependencies according to the upstream repository, then install `requirements/benchmark.txt` for this harness.

## 4. Run all methods

```bash
python runners/orb_slam3/benchmark.py --sequence Multi_Floor
python runners/rover_slam/benchmark.py --sequence Multi_Floor
CUDA_VISIBLE_DEVICES=0 python runners/droid_slam/run_subt.py \
  --sequence Multi_Floor --output results/DROID_SLAM_Results/Multi_Floor/run_01
python metrics/visualize_benchmark.py
```
