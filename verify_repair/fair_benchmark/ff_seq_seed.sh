#!/bin/bash
# FogFeat seed replicate for one LVS sequence: ffY_s<k> = ffY with the LOWO FogFeat model of seed k
s=$1; k=$2
w=$(echo $s | sed -E 's/LVS_(Cabin|Forest|Temple).*/\1/')
./run_fg.sh $s decF$k ffY_s$k tri_matches.npz tri_matches_aliked_ff_no${w}_s$k.npz
/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python evaluate.py --seq $s > logs/ffs_eval_$s.log 2>&1
echo "seqdone $s s$k $(date +%T)" >> logs/ffs_done.log
