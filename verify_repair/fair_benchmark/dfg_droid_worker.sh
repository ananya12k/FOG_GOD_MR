#!/bin/bash
# DROID (unmodified) on our defogged inputs <seq>__dfg; lock-based queue over "seq run"; retries infrastructure
# failures (e.g. CUDA OOM) up to 2 times, keeping failed attempts in results_failed_infra_retry/.
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
while read s r; do
  [ -f results/${s}__dfg/droid/run_0$r/run_meta.json ] && continue
  mkdir logs/claims_dfg/${s}_$r 2>/dev/null || continue
  until [ -f inputs/${s}__dfg/manifest.csv ]; do sleep 10; done
  for try in 1 2 3; do
    $P run_method.py --method droid --seq ${s}__dfg --run $r --gpu $1 >> logs/dfg_droid_$1.log 2>&1
    grep -q '"completed"' results/${s}__dfg/droid/run_0$r/run_meta.json 2>/dev/null && break
    if [ $try -lt 3 ]; then mkdir -p results_failed_infra_retry/${s}__dfg_try$try; mv results/${s}__dfg/droid/run_0$r results_failed_infra_retry/${s}__dfg_try$try/ 2>/dev/null; sleep 20; fi
  done
done < $2
echo "worker $1 finished $(date +%T)" >> logs/dfg_droid_$1.log
