#!/bin/bash
# multi-detector evidence pipeline for one sequence (waits for the ALIKED / DISK caches)
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
s=$1; R=inputs/$s
ready() { [ -f $1 ] && [ $(( $(date +%s) - $(stat -c %Y $1) )) -gt 20 ]; }
until ready $R/tri_matches_aliked.npz && ready $R/tri_matches_aliked_sin.npz && ready $R/tri_matches_disk.npz && ready $R/tri_matches_disk_sin.npz; do sleep 30; done
$P merge_caches.py dec $s tri_matches.npz tri_matches_sin.npz tri_matches_aliked.npz tri_matches_aliked_sin.npz > logs/mm_$s.log 2>&1
$P merge_caches.py val $s tri_matches_disk.npz tri_matches_disk_sin.npz >> logs/mm_$s.log 2>&1
[ -f $R/verified_ratios_dec.npy ] || $P verified_scale.py $s --tag=dec >> logs/mm_$s.log 2>&1
[ -f $R/verified_ratios_val.npy ] || $P verified_scale.py $s --tag=val >> logs/mm_$s.log 2>&1
[ -f $R/verified_pairs_dec.npz ] || $P verified_pairs.py $s --tag=dec >> logs/mm_$s.log 2>&1
./run_variant.sh mmD $s --order sgs --hybrid --validate --evid dec --val val
./run_variant.sh mmP $s --order sgs --gate dp --validate --evid dec --val val
echo "done mm $s $(date +%T)" >> logs/mm_done.log
