#!/bin/bash
# T2 fog: ORIGINAL baselines, default settings; skips runs already completed
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
SEQS="SmokeRoomFogLight_s2 SmokeRoomFogMedium_s2 SmokeRoomFogDense_s2"
done_run() { grep -q '"status": "completed"\|"status": "failed_rc-11"' results/$2/$1/run_0$3/run_meta.json 2>/dev/null; }
chain() { m=$1; g=$2; for s in $SEQS; do for r in 1 2 3; do done_run $m $s $r || $P run_method.py --method $m --seq $s --run $r --gpu $g >> logs/fog_baselines.log 2>&1; done; done; }
chain orb 0 & chain rover 0 & chain droid 1 & wait
echo FOGBASE_DONE >> logs/fog_baselines.log
