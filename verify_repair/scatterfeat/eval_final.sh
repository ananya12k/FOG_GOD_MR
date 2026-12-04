#!/bin/bash
cd /scratch/hanvitha/SLAM_Benchmark/scatterfeat
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
for l in train_v2.log train_v3.log train_plain_cont.log; do until grep -q "^done" logs/$l; do sleep 30; done; done
CUDA_VISIBLE_DEVICES=1 $P eval_pairs.py --per 100 --methods orb sift superpoint superpoint+clahe superpoint+dcp aliked disk \
  --ckpt "plainft_snapA=runs/ablate_plain_ft/snapA.pt" --ckpt "plainft_final=runs/plainft_cont/last.pt" \
  --ckpt "scatterpoint_v2=runs/scatterpoint_v2/last.pt" --ckpt "scatterpoint_v3=runs/scatterpoint_v3/last.pt" \
  --tag _final > logs/eval_final.log 2>&1
echo EVALDONE >> logs/eval_final.log
