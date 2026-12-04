#!/bin/bash
# one-at-a-time sensitivity of the final stage-2 settings (candD = --order sgs --hybrid --validate, beta 10, ratio 0.5, tau_dir 30, tau_rot 3)
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
S=$(ls -d inputs/LVS_* | xargs -n1 basename | grep -v __)
run() { name=$1; shift; echo "$S" | xargs -P 24 -I{} ./run_variant.sh $name {} --order sgs --hybrid --validate "$@"; }
run sens_beta5 --beta 5
run sens_beta20 --beta 20
run sens_ratio033 --ratio 0.33
run sens_ratio067 --ratio 0.67
run sens_tdir20 --tau-dir 20 --tau-rot 2
run sens_tdir45 --tau-dir 45 --tau-rot 5
echo SENSDONE >> logs/variants.log
