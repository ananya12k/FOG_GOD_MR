#!/bin/bash
# longer-trained FogFeat (ffL): ffLo = FogFeat-L alone; ffLY = SuperPoint + FogFeat-L (same pipeline as ffY)
s=$1
if [[ $s == LVS_* ]]; then w=$(echo $s | sed -E 's/LVS_(Cabin|Forest|Temple).*/\1/'); fw=ffL_no$w; else fw=ffL_all; fi
./run_fg.sh $s decLo ffLo tri_matches_aliked_$fw.npz
./run_fg.sh $s decLY ffLY tri_matches.npz tri_matches_aliked_$fw.npz
/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python evaluate.py --seq $s > logs/ffl_eval_$s.log 2>&1
echo "seqdone $s $(date +%T)" >> logs/ffl_done.log
