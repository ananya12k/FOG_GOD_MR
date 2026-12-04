#!/bin/bash
# lock-based task queue over (detector, input, sequence); usage: cache_worker.sh <gpu> <tasks file>
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
while read det sin seq; do
  out=inputs/$seq/tri_matches_${det}$([ "$sin" = sin ] && echo _sin).npz
  [ -f $out ] && continue
  mkdir logs/claims2/${det}_${sin}_${seq} 2>/dev/null || continue
  CUDA_VISIBLE_DEVICES=$1 $P tri_matches.py --det=$det $([ "$sin" = sin ] && echo --sin) $seq >> logs/cache_worker_$1.log 2>&1
done < $2
echo "worker $1 finished $(date +%T)" >> logs/cache_worker_$1.log
