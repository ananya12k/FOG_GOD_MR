#!/bin/bash
# OUR method's input normalisation + unmodified DROID, dev split (LVS Short), run 1
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
V=$1; G=$2
DEV=$(ls -d inputs/LVS_*Short_* | xargs -n1 basename | grep -v __)
for s in $DEV; do
  $P make_variant.py $V $s >> logs/sin_dev_make.log 2>&1
  [ -f results/${s}__$V/droid/run_01/run_meta.json ] || $P run_method.py --method droid --seq ${s}__$V --run 1 --gpu $G >> logs/sin_dev.log 2>&1
done
echo "DONE $V" >> logs/sin_dev.log
