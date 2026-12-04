#!/bin/bash
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
for s in SmokeRoomA_s2 SmokeRoomFogLight_s2 SmokeRoomFogMedium_s2 SmokeRoomFogDense_s2; do for r in 1 2 3; do
  $P run_method.py --method droid --seq $s --run $r --gpu 1 >> logs/droid_default.log 2>&1
done; done
