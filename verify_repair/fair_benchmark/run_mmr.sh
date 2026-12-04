#!/bin/bash
# raw-input multi-detector evidence: decisions = SuperPoint raw + ALIKED raw ('decR'); held-out = DISK raw ('disk')
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
s=$1; R=inputs/$s
ready() { [ -f $1 ] && [ $(( $(date +%s) - $(stat -c %Y $1) )) -gt 20 ]; }
until ready $R/tri_matches_aliked.npz && ready $R/tri_matches_disk.npz; do sleep 30; done
$P merge_caches.py decR $s tri_matches.npz tri_matches_aliked.npz > logs/mmr_$s.log 2>&1
[ -f $R/verified_ratios_decR.npy ] || $P verified_scale.py $s --tag=decR >> logs/mmr_$s.log 2>&1
[ -f $R/verified_ratios_disk.npy ] || $P verified_scale.py $s --tag=disk >> logs/mmr_$s.log 2>&1
[ -f $R/verified_pairs_decR.npz ] || $P verified_pairs.py $s --tag=decR >> logs/mmr_$s.log 2>&1
./run_variant.sh mmR $s --order sgs --hybrid --validate --evid decR --val disk
./run_variant.sh mmRP $s --order sgs --gate dp --validate --evid decR --val disk
echo "done mmr $s $(date +%T)" >> logs/mm_done.log
