#!/bin/bash
# usage: run_variant.sh <name> <seq> <args...>   -> verified_repair.py variant on 3 DROID runs (+ GapSLAM on top: <name>_gs)
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
name=$1; s=$2; shift 2
for r in run_01 run_02 run_03; do
  $P verified_repair.py --seq $s --run $r --name $name "$@" > logs/${name}_${s}_$r.log 2>&1
  $P gap_reanchor.py --seq $s --src $name --run $r --name ${name}_gs --gap geo > logs/${name}_gs_${s}_$r.log 2>&1
done
echo "done $name $s $(date +%T)" >> logs/variants.log
