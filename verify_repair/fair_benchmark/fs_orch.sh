#!/bin/bash
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark; L=/scratch/hanvitha/SLAM_Benchmark/scatterfeat/logs
until grep -q "^done" $L/train_fs_vhs_s0.log 2>/dev/null; do sleep 20; done
rm -rf logs/claims_ff/aliked_fs_*; for w in 0a 0b 1a 1b 2a 2b; do tmux new-session -d -s fsw$w "./cache_worker_ff.sh ${w:0:1} logs/fs_tasks.txt"; done
( echo SmokeRoom_s2; echo SmokeRoomA_s2; echo SmokeRoom_s1; grep -v LVS logs/fg_seqs.txt | grep -v "SmokeRoom_s1\|SmokeRoom_s2\|SmokeRoomA_s2"; grep LVS logs/fg_seqs.txt | grep dense; grep LVS logs/fg_seqs.txt | grep -v dense ) | xargs -P 14 -L 1 bash -c 'flock logs/locks/$0.fs.lock ./fs_seq.sh $0 fs_vhs_s0'
echo "MAINDONE $(date +%T)" >> logs/fs_done.log
for m in fs_dhs_s0 fs_vhs_s1; do ( echo SmokeRoom_s2; echo SmokeRoomA_s2; grep LVS logs/fg_seqs.txt | grep dense ) | sed "s/$/ $m/"; done | xargs -P 14 -L 1 bash -c 'flock logs/locks/$0.$1.lock ./fs_seq.sh $0 $1'
echo "ALLDONE $(date +%T)" >> logs/fs_done.log
