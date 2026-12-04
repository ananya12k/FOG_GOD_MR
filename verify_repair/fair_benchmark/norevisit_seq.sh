#!/bin/bash
# No-revisit setting: GapSLAM cannot re-anchor (no place seen twice), so the output is the repair alone, and the
# repair is allowed everywhere (no --exclude-post). Variant ffYn (FogFeat evidence) and mmRYn (SP+ALIKED).
s=$1; P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
for r in run_01 run_02 run_03; do
  $P verified_repair.py --seq $s --run $r --name ffYn --order sgs --hybrid --validate --evid decF --val disk > logs/ffYn_${s}_$r.log 2>&1
  $P verified_repair.py --seq $s --run $r --name mmRYn --order sgs --hybrid --validate --evid decR --val disk > logs/mmRYn_${s}_$r.log 2>&1
done
echo "nrdone $s $(date +%T)" >> logs/norevisit_done.log
