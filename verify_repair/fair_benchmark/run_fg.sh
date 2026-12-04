#!/bin/bash
# FogGlue evidence pipeline for one sequence.
# usage: run_fg.sh <seq> <tag> <variant name> <cache1> [cache2 ...]   (caches relative to inputs/<seq>/)
# decisions = merged caches (tag); held-out validation = pretrained DISK raw (independent of all training)
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
s=$1; tag=$2; name=$3; shift 3; R=inputs/$s
ready() { [ -f $1 ] && [ $(( $(date +%s) - $(stat -c %Y $1) )) -gt 20 ]; }
for c in "$@"; do until ready $R/$c; do sleep 30; done; done
$P merge_caches.py $tag $s "$@" > logs/fg_${tag}_$s.log 2>&1
[ -f $R/verified_ratios_$tag.npy ] || $P verified_scale.py $s --tag=$tag >> logs/fg_${tag}_$s.log 2>&1
[ -f $R/verified_pairs_$tag.npz ] || $P verified_pairs.py $s --tag=$tag >> logs/fg_${tag}_$s.log 2>&1
./run_variant.sh $name $s --order sgs --hybrid --validate --evid $tag --val disk --exclude-post
echo "done $name $s $(date +%T)" >> logs/fg_done.log
