#!/bin/bash
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
w() { until [ -f inputs/$1/verifiability.npy ]; do sleep 10; done; }
go() { CUDA_VISIBLE_DEVICES=$1 $P gap_reanchor.py --seq $2 --run $3 --name $4 ${5} > logs/geo_$2_$3_$4.log 2>&1; }
w SmokeRoom_s2; w SmokeRoom_s1; w SmokeRoomA_s2
for r in run_01 run_02 run_03; do
  go 0 SmokeRoom_s2 $r gapslam_geo & go 1 SmokeRoom_s1 $r gapslam_geo & go 2 SmokeRoomA_s2 $r gapslam_geo & wait
  go 0 SmokeRoom_s2 $r gapslam_geo_i20 "--min-inliers 20" & go 1 SmokeRoom_s2 $r gapslam_geo_i50 "--min-inliers 50" & wait
done
for s in SmokeRoomFogLight_s2 SmokeRoomFogMedium_s2 SmokeRoomFogDense_s2; do w $s; for r in run_01 run_02 run_03; do go $(( ${r: -1} - 1 )) $s $r gapslam_geo & done; wait; done
echo GEO_DONE > logs/geo_done.log
