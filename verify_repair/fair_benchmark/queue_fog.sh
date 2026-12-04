#!/bin/bash
# T2 controlled-fog benchmark (SmokeRoom clear segment + homogeneous fog, 3 densities)
SF=/scratch/hanvitha/SLAM_Benchmark/scatterfeat
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
until grep -q "SmokeRoomFogMedium_s2" logs/prepare_fog.log; do sleep 30; done
until [ -f $SF/exports/scatterpoint_v5rsa_trust_294x480/onnxmodel/superpoint.onnx ]; do sleep 30; done
SEQS="SmokeRoomFogLight_s2 SmokeRoomFogMedium_s2 SmokeRoomFogDense_s2"
( for s in $SEQS; do for r in 1 2 3; do $P run_method.py --method orb --seq $s --run $r >> logs/fog.log 2>&1; done; done ) &
( for s in $SEQS; do for r in 1 2 3; do DROID_BUFFER=320 $P run_method.py --method droid --seq $s --run $r --gpu 1 >> logs/fog.log 2>&1; done; done ) &
( for s in $SEQS; do for r in 1 2 3; do $P run_method.py --method rover --seq $s --run $r --gpu 2 >> logs/fog.log 2>&1; done; done
  tg_env() { eval "$($P $SF/tg_env.py $1)"; }
  for s in $SEQS; do for r in 1 2 3; do
    ( tg_env scatterpoint_v5; $P run_method.py --method tg_v5 --seq $s --run $r --gpu 2 --onnx-dir $SF/exports/scatterpoint_v5_trust_294x480 >> logs/fog.log 2>&1 )
    ( tg_env scatterpoint_v5rsa; $P run_method.py --method tg_v5rsa --seq $s --run $r --gpu 0 --onnx-dir $SF/exports/scatterpoint_v5rsa_trust_294x480 >> logs/fog.log 2>&1 )
  done; done ) &
wait; echo FOG_DONE >> logs/fog.log
