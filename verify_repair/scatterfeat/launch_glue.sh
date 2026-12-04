#!/bin/bash
# FogGlue training runs (2 per GPU). Pre-registered final models: fogglue_aliked, fogglue_sp (seed 0, last checkpoint).
cd /scratch/hanvitha/SLAM_Benchmark/scatterfeat
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
M=${MIN:-150}
run() { a="${*:3}"; tmux new-session -d -s tr_$2 "CUDA_VISIBLE_DEVICES=$1 $P train_glue.py --name $2 $a --minutes $M > logs/train_$2.log 2>&1"; }
run 0 fogglue_aliked --feat aliked
run 0 fogglue_aliked_s1 --feat aliked --seed 1
run 1 fogglue_sp --feat superpoint
run 1 clearglue_sp --feat superpoint --no-fog
run 2 clearglue_aliked --feat aliked --no-fog
run 2 fogglue_aliked_homog --feat aliked --p-video 0
