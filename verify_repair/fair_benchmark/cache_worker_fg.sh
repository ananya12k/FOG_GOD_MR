#!/bin/bash
# lock-based queue over (detector, fine-tuned matcher, sequence); usage: cache_worker_fg.sh <gpu> <tasks file>
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
while read det glue seq; do
  out=inputs/$seq/tri_matches_${det}_${glue}.npz
  [ -f $out ] && continue
  mkdir logs/claims_fg2/${det}_${glue}_${seq} 2>/dev/null || continue
  CUDA_VISIBLE_DEVICES=$1 $P tri_matches.py --det=$det --glue=$glue $seq >> logs/cache_worker_fg_$1.log 2>&1
done < $2
echo "worker $1 finished $(date +%T)" >> logs/cache_worker_fg_$1.log
