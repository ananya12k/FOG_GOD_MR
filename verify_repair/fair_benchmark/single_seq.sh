#!/bin/bash
# Single-detector evidence ablation (identical pipeline to ffY / mmRY, only the decision evidence differs):
#   alY  = pretrained ALIKED alone;  ffoY = FogFeat alone (LVS: LOWO model ff_no<World>; SubT: ff_all). No SuperPoint.
s=$1
exec 9>logs/locks/$s.single.lock; flock 9
grep -q "^seqdone $s " logs/single_done.log 2>/dev/null && exit 0
if [[ $s == LVS_* ]]; then w=$(echo $s | sed -E 's/LVS_(Cabin|Forest|Temple).*/\1/'); fw=ff_no$w; else fw=ff_all; fi
./run_fg.sh $s decAo alY tri_matches_aliked.npz
./run_fg.sh $s decFo ffoY tri_matches_aliked_$fw.npz
/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python evaluate.py --seq $s > logs/single_eval_$s.log 2>&1
echo "seqdone $s $(date +%T)" >> logs/single_done.log
