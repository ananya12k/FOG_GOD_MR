#!/bin/bash
cd /scratch/hanvitha/SLAM_Benchmark/scatterfeat
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
until grep -q "^done" logs/train_plain.log; do sleep 20; done
cp runs/ablate_plain_ft/last.pt runs/ablate_plain_ft/final95.pt
CUDA_VISIBLE_DEVICES=2 nohup $P train.py --name scatterpoint_v3 --stem-version 3 --init-from runs/ablate_plain_ft/final95.pt --minutes 75 > logs/train_v3.log 2>&1 &
until grep -q ALLDONE /scratch/hanvitha/SLAM_Benchmark/fair_benchmark/logs/queue.log; do sleep 20; done
CUDA_VISIBLE_DEVICES=0 nohup $P train.py --name plainft_cont --no-stem --no-film --no-rel --init-from runs/ablate_plain_ft/final95.pt --minutes 75 > logs/train_plain_cont.log 2>&1 &
wait
