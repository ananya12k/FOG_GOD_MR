#!/bin/bash
# GPU0 queue: fair baselines. Each chain runs sequentially; chains run in parallel.
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
SEQS=${SEQS:-"SmokeRoom_s2 SmokeRoom_s1"}
chain() { m=$1; for s in $SEQS; do for r in 1 2 3; do $P run_method.py --method $m --seq $s --run $r --gpu 0 >> logs/$m.log 2>&1; done; done; }
chain orb & chain rover & chain droid & wait
echo ALLDONE >> logs/queue.log
