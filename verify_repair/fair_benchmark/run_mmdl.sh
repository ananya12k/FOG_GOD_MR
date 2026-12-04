#!/bin/bash
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
s=$1
until grep -q "done mm $s " logs/mm_done.log; do sleep 30; done
./run_variant.sh mmDL $s --order sgs --hybrid --validate --evid dec --val val --len ratio
echo "done mmDL $s $(date +%T)" >> logs/mm_done.log
