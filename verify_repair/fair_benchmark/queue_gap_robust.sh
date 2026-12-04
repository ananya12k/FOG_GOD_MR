#!/bin/bash
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
until [ $(grep -l -E "^wrote|Error|too few" logs/gapb_run0{1,2,3}.log 2>/dev/null | wc -l) -ge 3 ]; do sleep 10; done
for r in 1 2 3; do CUDA_VISIBLE_DEVICES=$((r-1)) $P gap_reanchor.py --seq SmokeRoom_s1 --run run_0$r --name droid_gapblend > logs/gapb_s1_run0$r.log 2>&1 & done; wait
for qv in 0.15 0.35; do for r in 1 2 3; do CUDA_VISIBLE_DEVICES=$((r-1)) $P gap_reanchor.py --run run_0$r --vis-quantile $qv --name droid_gapblend_q$qv > logs/gapb_q${qv}_run0$r.log 2>&1 & done; wait; done
echo GAPROBUST_DONE >> logs/gapb_s1_run01.log
