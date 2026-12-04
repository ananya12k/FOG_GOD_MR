#!/bin/bash
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
for s in SmokeRoom_s2 SmokeRoom_s1; do for r in 1 2 3; do
  $P run_method.py --method sp_sin --seq $s --run $r --gpu 0 --onnx-dir /scratch/hanvitha/SLAM_Benchmark/scatterfeat/exports/sp_sin_294x480 >> logs/sp_sin.log 2>&1
done; done
