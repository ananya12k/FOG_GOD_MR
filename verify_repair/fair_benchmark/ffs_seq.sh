#!/bin/bash
# ffSY: decisions = FogFeat-SuperPoint + FogFeat-ALIKED (both distilled; pretrained LightGlue), held-out validation
# = pretrained DISK. LVS: leave-one-world-out models; SubT: models trained on all LVS worlds (SmokeRoom never seen).
s=$1
if [[ $s == LVS_* ]]; then w=$(echo $s | sed -E 's/LVS_(Cabin|Forest|Temple).*/\1/'); a=ff_no$w; b=ffsp_no$w; else a=ff_all; b=ffsp_all; fi
./run_fg.sh $s decFS ffSY tri_matches_sp_$b.npz tri_matches_aliked_$a.npz
/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python evaluate.py --seq $s > logs/ffsy_eval_$s.log 2>&1
echo "seqdone $s $(date +%T)" >> logs/ffsy_done.log
