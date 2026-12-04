#!/bin/bash
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
until [ -f logs/geo_done.log ]; do sleep 15; done
for r in 1 2 3; do CUDA_VISIBLE_DEVICES=$((r-1)) $P gap_reanchor.py --seq SmokeRoomA_s2 --run run_0$r --name gapslam_geo > logs/geo_SmokeRoomA_s2_run_0${r}_gapslam_geo.log 2>&1 & done; wait
echo FOLDA_DONE > logs/foldA_rerun_done.log
