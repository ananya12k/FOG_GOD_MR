#!/bin/bash
# Final system pipeline. All thresholds/vocabulary from TRAINING data only.
SF=/scratch/hanvitha/SLAM_Benchmark/scatterfeat
FB=/scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
cd $SF
until grep -q "^done" logs/train_v5.log; do sleep 20; done
# 1. in parallel: trust-head geometric adaptation (train fold) | vocabulary on v5 descriptors (training sequences)
CUDA_VISIBLE_DEVICES=0 $P adapt_real.py --base scatterpoint_v5 --name scatterpoint_v5rsa --steps 600 > logs/adapt_v5rsa.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $P train_vocab.py --run scatterpoint_v5 --frames 2000 --kp 300 --out vocab/scatterpoint_v5.yml.gz > logs/vocab_v5.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $P calibrate_trust.py scatterpoint_v5 > logs/calib_scatterpoint_v5.log 2>&1
wait
CUDA_VISIBLE_DEVICES=0 $P calibrate_trust.py scatterpoint_v5rsa > logs/calib_scatterpoint_v5rsa.log 2>&1
for M in scatterpoint_v5 scatterpoint_v5rsa; do
  TM=$($P -c "import json;print(json.load(open('runs/$M/trust_calibration.json'))['tau_match'])")
  CUDA_VISIBLE_DEVICES="" $P export_onnx.py --ckpt runs/$M/last.pt --out exports/${M}_trust_294x480 --hw 294 480 --score-mode trust --min-trust $TM > logs/export_${M}_trust.log 2>&1
done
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
