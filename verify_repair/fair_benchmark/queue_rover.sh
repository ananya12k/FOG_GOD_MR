#!/bin/bash
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
for s in SmokeRoom_s2 SmokeRoom_s1; do for r in 1 2 3; do $P run_method.py --method rover --seq $s --run $r --gpu 2 >> logs/rover.log 2>&1; done; done
