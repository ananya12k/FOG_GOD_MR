#!/bin/bash
# FogFeat seed ENSEMBLE for one LVS sequence: ffE = ffY with the evidence of the three LOWO FogFeat models
# (seeds 0, 1, 2; all trained without this world) pooled before verification. Fixed design, no selection.
s=$1
w=$(echo $s | sed -E 's/LVS_(Cabin|Forest|Temple).*/\1/')
./run_fg.sh $s decE ffE tri_matches.npz tri_matches_aliked_ff_no${w}.npz tri_matches_aliked_ff_no${w}_s1.npz tri_matches_aliked_ff_no${w}_s2.npz
/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python evaluate.py --seq $s > logs/ffe_eval_$s.log 2>&1
echo "seqdone $s ffE $(date +%T)" >> logs/ffe_done.log
