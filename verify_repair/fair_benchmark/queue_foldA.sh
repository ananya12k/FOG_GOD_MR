#!/bin/bash
# baselines on the held-out test fold (SmokeRoomA_s2)
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
for r in 1 2 3; do $P run_method.py --method orb --seq SmokeRoomA_s2 --run $r >> logs/foldA.log 2>&1; done &
for r in 1 2 3; do $P run_method.py --method rover --seq SmokeRoomA_s2 --run $r --gpu 2 >> logs/foldA.log 2>&1; done &
for r in 1 2 3; do DROID_BUFFER=320 $P run_method.py --method droid --seq SmokeRoomA_s2 --run $r --gpu 1 >> logs/foldA.log 2>&1; done &
wait
