#!/bin/bash
# soft integration only: trust-weighted pose-opt/BA, NO gates; new vs original vocabulary
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python; SF=/scratch/hanvitha/SLAM_Benchmark/scatterfeat
for r in 1 2 3; do
  ( export ROVER_TG=1 TG_WEIGHT=1 ROVER_VOC=$SF/vocab/scatterpoint_v5.yml.gz; $P run_method.py --method soft_v5rsa_newvoc --seq SmokeRoomA_s2 --run $r --gpu $(( r-1 )) --onnx-dir $SF/exports/scatterpoint_v5rsa_soft_294x480 >> logs/soft.log 2>&1 ) &
  ( export ROVER_TG=1 TG_WEIGHT=1; $P run_method.py --method soft_v5rsa_origvoc --seq SmokeRoomA_s2 --run $r --gpu $(( r % 3 )) --onnx-dir $SF/exports/scatterpoint_v5rsa_soft_294x480 >> logs/soft.log 2>&1 ) &
done; wait; echo SOFT_DONE >> logs/soft.log
