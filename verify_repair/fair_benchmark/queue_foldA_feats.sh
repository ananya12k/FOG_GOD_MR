#!/bin/bash
# features-only ablations on held-out fold A (original Rover back-end, no trust gating)
SF=/scratch/hanvitha/SLAM_Benchmark/scatterfeat
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
for pair in "scatterpoint_v4:scatterpoint_v4_294x480" "scatterpoint_v5:scatterpoint_v5_294x480" "sp_sin:sp_sin_294x480"; do
  M=${pair%%:*}; E=${pair##*:}
  until [ -f $SF/exports/$E/onnxmodel/superpoint.onnx ]; do sleep 30; done
  for r in 1 2 3; do $P run_method.py --method $M --seq SmokeRoomA_s2 --run $r --gpu 1 --onnx-dir $SF/exports/$E >> logs/foldA_feats.log 2>&1; done
done
