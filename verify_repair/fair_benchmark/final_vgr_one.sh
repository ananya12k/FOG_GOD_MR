#!/bin/bash
# frozen method on one sequence, 3 DROID runs: verified repair (vgr) then GapSLAM on top (ours)
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
s=$1
until [ -f inputs/$s/tri_matches.npz ] && ! pgrep -f "tri_matches.py.* $s( |$)" > /dev/null; do sleep 30; done
[ -f inputs/$s/verified_ratios.npy ] || $P verified_scale.py $s > logs/vs_$s.log 2>&1
for r in run_01 run_02 run_03; do
  $P verified_repair.py --seq $s --run $r --name vgr --order sgs > logs/vgr_${s}_$r.log 2>&1
  $P gap_reanchor.py --seq $s --src vgr --run $r --name ours --gap geo > logs/ours_${s}_$r.log 2>&1
done
echo "done $s" >> logs/final_vgr.log
