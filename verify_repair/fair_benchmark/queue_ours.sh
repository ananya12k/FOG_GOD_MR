#!/bin/bash
# usage: queue_ours.sh <run_name> <method_name> <gpu> <train_log>
# exports the run's final checkpoint for Rover-SLAM (480x294 for SmokeRoom) and runs the fair benchmark
set -e
RUN=$1; NAME=$2; GPU=$3; TLOG=$4
SF=/scratch/hanvitha/SLAM_Benchmark/scatterfeat
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
cd $SF
until grep -q "^done" logs/$TLOG; do sleep 30; done
CUDA_VISIBLE_DEVICES="" $P export_onnx.py --ckpt runs/$RUN/last.pt --out exports/${NAME}_294x480 --hw 294 480 > logs/export_$NAME.log 2>&1
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
for s in SmokeRoom_s2 SmokeRoom_s1; do for r in 1 2 3; do
  $P run_method.py --method $NAME --seq $s --run $r --gpu $GPU --onnx-dir $SF/exports/${NAME}_294x480 >> logs/$NAME.log 2>&1
done; done
echo FINISHED >> logs/$NAME.log
