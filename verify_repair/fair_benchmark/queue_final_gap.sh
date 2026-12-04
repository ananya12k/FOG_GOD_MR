#!/bin/bash
# Final method on every test set; 3 GPUs. Base = ORIGINAL DROID runs (unmodified).
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
go() { CUDA_VISIBLE_DEVICES=$1 $P gap_reanchor.py --seq $2 --run $3 --name ${4:-gapslam} ${5} > logs/final_gap_$2_$3_${4:-gapslam}.log 2>&1; }
for r in run_01 run_02 run_03; do
  go 0 SmokeRoom_s2 $r & go 1 SmokeRoom_s1 $r & go 2 SmokeRoomA_s2 $r & wait
  go 0 SmokeRoomFogLight_s2 $r & go 1 SmokeRoomFogMedium_s2 $r & go 2 SmokeRoomFogDense_s2 $r & wait
  go 0 SmokeRoom_s2 $r gapslam_q0.15 "--vis-quantile 0.15" & go 1 SmokeRoom_s2 $r gapslam_q0.35 "--vis-quantile 0.35" & wait
done
echo FINALGAP_DONE >> logs/final_gap_done.log
