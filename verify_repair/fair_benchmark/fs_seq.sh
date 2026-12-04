#!/bin/bash
# SubT-MRS-only FogFeat (model $2, default fs_vhs_s0): fsY = SuperPoint + FogFeat, fsO = FogFeat alone (same pipeline as ffY).
s=$1; m=${2:-fs_vhs_s0}; tg=$(echo $m | sed 's/fs_//; s/_//g')
./run_fg.sh $s dS$tg ${m}Y tri_matches.npz tri_matches_aliked_$m.npz
./run_fg.sh $s dO$tg ${m}O tri_matches_aliked_$m.npz
if [[ $s == SmokeRoom_s1 || $s == SmokeRoom_s2 || $s == SmokeRoomA_s2 ]]; then
  for r in run_01 run_02 run_03; do
    P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
    $P gap_scale.py --seq $s --run $r --src ${m}Y --name ${m}Yt --evid dS$tg > logs/${m}Yt_${s}_$r.log 2>&1
    $P scale_fuse.py --seq $s --run $r --src ${m}Y --name ${m}Yf --evid dS$tg > logs/${m}Yf_${s}_$r.log 2>&1
    $P bridge_ev.py --seq $s --run $r --src ${m}Y_gs --name ${m}Y_gsb --cache tri_matches_aliked_$m.npz > logs/${m}Ygsb_${s}_$r.log 2>&1
  done
fi
/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python evaluate.py --seq $s > logs/fs_eval_${m}_$s.log 2>&1
echo "seqdone $m $s $(date +%T)" >> logs/fs_done.log
