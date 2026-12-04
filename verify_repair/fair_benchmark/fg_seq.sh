#!/bin/bash
# trained-matcher variants for one sequence, serially (avoids concurrent writes to one sequence's inputs)
#  lvY : pretrained SP + ALIKED-FogGlue trained on the OTHER two LVS worlds (leave-one-world-out), held-out DISK
#  dsY : SP + ALIKED FogGlue trained on SubT-MRS non-test sequences with synthetic fog (all sequences)
#  dsAY: pretrained SP + SubT-trained ALIKED FogGlue
s=$1
if [[ $s == LVS_* ]]; then
  w=$(echo $s | sed -E 's/LVS_(Cabin|Forest|Temple).*/\1/')
  ./run_fg.sh $s decL lvY tri_matches.npz tri_matches_aliked_lvsA_no$w.npz
fi
./run_fg.sh $s decD dsY tri_matches_sp_distill_sp.npz tri_matches_aliked_distill_aliked.npz
[[ $s == LVS_* ]] && ./run_fg.sh $s decDA dsAY tri_matches.npz tri_matches_aliked_distill_aliked.npz
/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python evaluate.py --seq $s > logs/fg_eval_$s.log 2>&1
echo "seqdone $s $(date +%T)" >> logs/fg_done.log
