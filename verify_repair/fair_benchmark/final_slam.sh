#!/bin/bash
# Final system pipeline. All thresholds/vocabulary from TRAINING data only.
SF=/scratch/hanvitha/SLAM_Benchmark/scatterfeat
FB=/scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
cd $FB
tg_env() { eval "$($P $SF/tg_env.py $1)"; }
run() { ( tg_env $6; $P run_method.py --method $1 --seq $2 --run $3 --gpu $4 --onnx-dir $SF/exports/$5 >> logs/final.log 2>&1 ); }
# 2. held-out fold A: 3 runs each, spread over 3 GPUs
for r in 1 2 3; do
  run tg_v5rsa SmokeRoomA_s2 $r $(( (r-1) % 3 )) scatterpoint_v5rsa_trust_294x480 scatterpoint_v5rsa &
  run tg_v5    SmokeRoomA_s2 $r $(( r % 3 ))     scatterpoint_v5_trust_294x480    scatterpoint_v5 &
done; wait
# 3. zero-shot full sequence (v5 never saw SmokeRoom)
for r in 1 2 3; do run tg_v5 SmokeRoom_s2 $r $(( r-1 )) scatterpoint_v5_trust_294x480 scatterpoint_v5 & done; wait
echo FINAL_DONE >> logs/final.log
