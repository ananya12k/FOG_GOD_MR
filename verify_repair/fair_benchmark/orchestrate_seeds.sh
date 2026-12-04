#!/bin/bash
# FogFeat seed replicates (seeds 1, 2; clean 75-min schedule) on LVS under LOWO -> seed-variance report
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
O=/scratch/hanvitha/SLAM_Benchmark/overnight; L=/scratch/hanvitha/SLAM_Benchmark/scatterfeat/logs
R="ff_noCabin_s1 ff_noForest_s1 ff_noTemple_s1 ff_noCabin_s2 ff_noForest_s2 ff_noTemple_s2"
for r in $R; do until grep -q "^done\|Traceback" $L/train_$r.log 2>/dev/null; do sleep 60; done; done
echo "- $(date +%H:%M) [ff-seeds] seed replicates trained" >> $O/STATUS.md
for w in 0e 1e 2e 0f 1f 2f; do tmux new-session -d -s ffs$w "./cache_worker_ff.sh ${w:0:1} logs/ffs_tasks.txt"; done
ord=$( (grep LVS logs/fg_seqs.txt | grep dense; grep LVS logs/fg_seqs.txt | grep -v dense) )
for k in 1 2; do echo "$ord" | sed "s/$/ $k/"; done | xargs -P 14 -L 1 bash -c 'flock logs/locks/$0.lock ./ff_seq_seed.sh $0 $1'
$P dense_report.py droid mmRY_gs ffY_gs ffY_s1_gs ffY_s2_gs > logs/ff_seeds_report.txt 2>&1
echo "- $(date +%H:%M) [ff-seeds] seed report: fair_benchmark/logs/ff_seeds_report.txt" >> $O/STATUS.md
