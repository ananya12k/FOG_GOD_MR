#!/bin/bash
# candD = hybrid gate + jackknifed scale + held-out validation on SIN-match evidence; waits for the SIN cache.
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
s=$1
until [ -f inputs/$s/tri_matches_sin.npz ] && [ $(( $(date +%s) - $(stat -c %Y inputs/$s/tri_matches_sin.npz) )) -gt 20 ]; do sleep 20; done
sleep 5
[ -f inputs/$s/verified_ratios_sin.npy ] || $P verified_scale.py $s --sin-only > logs/vss_$s.log 2>&1
./run_variant.sh candD $s --order sgs --hybrid --validate
