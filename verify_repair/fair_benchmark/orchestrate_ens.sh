#!/bin/bash
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python; O=/scratch/hanvitha/SLAM_Benchmark/overnight
( grep LVS logs/fg_seqs.txt | grep dense; grep LVS logs/fg_seqs.txt | grep -v dense ) | xargs -P 8 -L 1 bash -c 'flock logs/locks/$0.ens.lock ./ffE_seq.sh $0'
until [ -f logs/ff_seeds_report.txt ] && grep -q "worst\|===" logs/ff_seeds_report.txt; do sleep 60; done
$P dense_report.py droid mmRY_gs ffY_gs ffY_s1_gs ffY_s2_gs ffE_gs > logs/ff_ens_report.txt 2>&1
echo "- $(date +%H:%M) [ff-ens] seed-ensemble report: fair_benchmark/logs/ff_ens_report.txt" >> $O/STATUS.md
