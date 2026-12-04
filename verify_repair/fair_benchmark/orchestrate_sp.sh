#!/bin/bash
# FogFeat-SuperPoint: wait for training -> caches -> ffSY variant (LVS LOWO + SubT) -> reports
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
O=/scratch/hanvitha/SLAM_Benchmark/overnight; L=/scratch/hanvitha/SLAM_Benchmark/scatterfeat/logs
for r in ffsp_noCabin ffsp_noForest ffsp_noTemple ffsp_all; do until grep -q "^done\|Traceback" $L/train_$r.log 2>/dev/null; do sleep 60; done; done
echo "- $(date +%H:%M) [ffsp] FogFeat-SP trained: $(for r in ffsp_noCabin ffsp_noForest ffsp_noTemple ffsp_all; do echo -n "$r $(grep '^step' $L/train_$r.log | tail -1 | cut -d' ' -f2,5-); "; done)" >> $O/STATUS.md
for w in 0g 1g 2g 0h 1h 2h; do tmux new-session -d -s fsp$w "./cache_worker_ff.sh ${w:0:1} logs/ffsp_tasks.txt"; done
ord=$( (grep LVS logs/fg_seqs.txt | grep dense; grep LVS logs/fg_seqs.txt | grep -v dense; grep -v LVS logs/fg_seqs.txt) )
echo "$ord" | xargs -P 14 -I{} flock logs/locks/{}.lock ./ffs_seq.sh {}
$P dense_report.py droid mmRY_gs ffY_gs ffSY_gs > logs/ffsy_report.txt 2>&1
$P dense_report.py mmRY_gs ffSY_gs 2>&1 | grep -E " vs |worst" >> logs/ffsy_report.txt
echo "- $(date +%H:%M) [ffsp] ffSY evaluated: fair_benchmark/logs/ffsy_report.txt" >> $O/STATUS.md
