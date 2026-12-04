#!/bin/bash
# FogFeat variant for one sequence:
#  ffY: decisions = pretrained SP + FogFeat-ALIKED (+ pretrained LightGlue); held-out validation = pretrained DISK.
#       LVS: FogFeat trained on the OTHER two worlds (leave-one-world-out) + SubT-train synthetic fog;
#       SubT: FogFeat trained on all LVS worlds + SubT-train synthetic fog (SmokeRoom never seen).
s=$1
if [[ $s == LVS_* ]]; then
  w=$(echo $s | sed -E 's/LVS_(Cabin|Forest|Temple).*/\1/'); fw=ff_no$w
else
  fw=ff_all
fi
./run_fg.sh $s decF ffY tri_matches.npz tri_matches_aliked_$fw.npz
/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python evaluate.py --seq $s > logs/ff_eval_$s.log 2>&1
echo "seqdone $s $(date +%T)" >> logs/ff_done.log
