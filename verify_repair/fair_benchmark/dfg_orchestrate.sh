#!/bin/bash
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
O=/scratch/hanvitha/SLAM_Benchmark/overnight; L=/scratch/hanvitha/SLAM_Benchmark/scatterfeat/logs
for r in dfg_noCabin dfg_noForest dfg_noTemple dfg_all; do until grep -q "^done\|Traceback" $L/train_$r.log 2>/dev/null; do sleep 30; done; done
echo "- $(date +%H:%M) [dfg] DefogNet trained: $(for r in dfg_noCabin dfg_noForest dfg_noTemple dfg_all; do echo -n "$r $(grep '^step' $L/train_$r.log | tail -1 | cut -d' ' -f2,5-); "; done)" >> $O/STATUS.md
ord=$( (grep LVS logs/fg_seqs.txt | grep dense; grep LVS logs/fg_seqs.txt | grep -v dense; grep -v LVS logs/fg_seqs.txt) )
echo "$ord" > logs/dfg_order.txt
for r in 1 2 3; do echo "$ord" | sed "s/$/ $r/"; done | sort -s -k1,1 --stable > /dev/null
( for s in $ord; do for r in 1 2 3; do echo "$s $r"; done; done ) > logs/dfg_tasks.txt
split -n r/3 logs/dfg_order.txt logs/dfg_mk_
i=0; for f in logs/dfg_mk_*; do CUDA_VISIBLE_DEVICES=$i $P make_defog_variant.py $(cat $f) > logs/dfg_make_$i.log 2>&1 & i=$((i+1)); done
for w in 0a 1a 2a 0b 1b 2b; do tmux new-session -d -s dfd$w "./dfg_droid_worker.sh ${w:0:1} logs/dfg_tasks.txt"; done
echo "$ord" | xargs -P 14 -I{} flock logs/locks/{}.lock ./dfg_seq.sh {}
wait
$P dense_report.py droid mmRY_gs ffY_gs dfgdroid dfY_gs > logs/dfg_report.txt 2>&1
$P dense_report.py ffY_gs dfY_gs 2>&1 | grep -E " vs |worst|LOWO" >> logs/dfg_report.txt
echo "- $(date +%H:%M) [dfg] evaluated: fair_benchmark/logs/dfg_report.txt" >> $O/STATUS.md
