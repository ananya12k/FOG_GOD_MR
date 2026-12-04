#!/bin/bash
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
O=/scratch/hanvitha/SLAM_Benchmark/overnight
miss=$(for s in $(cat logs/dfg_order.txt); do [ -f inputs/${s}__dfg/manifest.csv ] || echo $s; done)
for s in $miss; do rm -rf inputs/${s}__dfg; done
[ -n "$miss" ] && CUDA_VISIBLE_DEVICES=0 $P make_defog_variant.py $miss > logs/dfg_make_restart.log 2>&1 &
for w in 0a 1a 2a 0b 1b 2b; do tmux new-session -d -s dfd$w "./dfg_droid_worker.sh ${w:0:1} logs/dfg_tasks.txt"; done
cat logs/dfg_order.txt | xargs -P 14 -I{} flock logs/locks/{}.lock ./dfg_seq.sh {}
wait
$P dense_report.py droid mmRY_gs ffY_gs dfgdroid dfY_gs > logs/dfg_report.txt 2>&1
$P dense_report.py ffY_gs dfY_gs 2>&1 | grep -E " vs |worst|LOWO" >> logs/dfg_report.txt
echo "- $(date +%H:%M) [dfg] evaluated: fair_benchmark/logs/dfg_report.txt" >> $O/STATUS.md
