#!/bin/bash
# candidates A (crossing-checked gate + jackknifed scale) and B (EM posterior gate + jackknifed scale),
# each also with GapSLAM on top; 3 DROID runs per sequence. Usage: run_candidates.sh <seq>
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
s=$1
[ -f inputs/$s/verified_pairs.npz ] || $P verified_pairs.py $s > logs/vp_$s.log 2>&1
[ -f inputs/$s/verified_ratios.npy ] || $P verified_scale.py $s > logs/vs_$s.log 2>&1
for r in run_01 run_02 run_03; do
  $P verified_repair.py --seq $s --run $r --name candA --order sgs > logs/candA_${s}_$r.log 2>&1
  $P gap_reanchor.py --seq $s --src candA --run $r --name candA_gs --gap geo > logs/candA_gs_${s}_$r.log 2>&1
  $P posterior_repair.py --seq $s --run $r --name candB > logs/candB_${s}_$r.log 2>&1
  $P gap_reanchor.py --seq $s --src candB --run $r --name candB_gs --gap geo > logs/candB_gs_${s}_$r.log 2>&1
done
echo "done $s $(date +%T)" >> logs/candidates.log
