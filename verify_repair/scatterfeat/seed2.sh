#!/bin/bash
# second training seed of the final model (robustness), same recipe, then same post-processing + fold-A SLAM
SF=/scratch/hanvitha/SLAM_Benchmark/scatterfeat; FB=/scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
cd $SF
until grep -q "^done" logs/train_v6.log; do sleep 20; done
CUDA_VISIBLE_DEVICES=2 $P train.py --name scatterpoint_v5s1 --seed 1 --sin --no-stem --no-film --rel-target scene --init-from runs/ablate_plain_ft/snapA.pt --minutes 200 > logs/train_v5s1.log 2>&1
CUDA_VISIBLE_DEVICES=2 $P adapt_real.py --base scatterpoint_v5s1 --name scatterpoint_v5s1rsa --steps 600 > logs/adapt_v5s1rsa.log 2>&1
CUDA_VISIBLE_DEVICES=2 $P train_vocab.py --run scatterpoint_v5s1 --frames 2000 --kp 300 --out vocab/scatterpoint_v5s1.yml.gz > logs/vocab_v5s1.log 2>&1
CUDA_VISIBLE_DEVICES=2 $P calibrate_trust.py scatterpoint_v5s1rsa > logs/calib_scatterpoint_v5s1rsa.log 2>&1
TM=$($P -c "import json;print(json.load(open('runs/scatterpoint_v5s1rsa/trust_calibration.json'))['tau_match'])")
CUDA_VISIBLE_DEVICES="" $P export_onnx.py --ckpt runs/scatterpoint_v5s1rsa/last.pt --out exports/scatterpoint_v5s1rsa_trust_294x480 --hw 294 480 --score-mode trust --min-trust $TM > logs/export_v5s1rsa.log 2>&1
cd $FB
for r in 1 2 3; do ( eval "$($P $SF/tg_env.py scatterpoint_v5s1rsa)"; $P run_method.py --method tg_v5s1rsa --seq SmokeRoomA_s2 --run $r --gpu $(( r-1 )) --onnx-dir $SF/exports/scatterpoint_v5s1rsa_trust_294x480 >> logs/seed2.log 2>&1 ) & done; wait
echo SEED2_DONE >> logs/seed2.log
