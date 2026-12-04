#!/bin/bash
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
S=SmokeRoomFogBank_s2
until grep -q "SmokeRoomFogBank_s2" logs/prepare_fogbank.log; do sleep 10; done
# visibility labels from the FOGGED images (bank frames become dense), image-only
$P - <<'PY'
import pandas as pd, cv2, numpy as np
from prepare_subt import visibility_stats
from common import INPUTS
d=INPUTS/"SmokeRoomFogBank_s2"; lab=pd.read_csv(d/"labels.csv")
paths=[l.split(",",1)[1] for l in (d/"manifest.csv").read_text().splitlines() if l.strip()]
st=np.array([visibility_stats(cv2.imread(p)) for p in paths])
lab["rms_contrast"],lab["grad_energy"],lab["dcp_transmission"],lab["brightness"]=st.T
lab.to_csv(d/"labels.csv",index=False); print("labels", (st[:,2]<0.43).mean())
PY
CUDA_VISIBLE_DEVICES=2 $P verifiability.py $S > logs/verif_$S.log 2>&1
( for r in 1 2 3; do $P run_method.py --method orb --seq $S --run $r >> logs/fogbank.log 2>&1; done ) &
( for r in 1 2 3; do $P run_method.py --method droid --seq $S --run $r --gpu 1 >> logs/fogbank.log 2>&1; done
  for r in run_01 run_02 run_03; do CUDA_VISIBLE_DEVICES=1 $P gap_reanchor.py --seq $S --run $r --name gapslam_geo > logs/geo_${S}_${r}.log 2>&1; done ) &
( for r in 1 2 3; do $P run_method.py --method rover --seq $S --run $r --gpu 2 >> logs/fogbank.log 2>&1; done ) &
wait; echo FOGBANK_DONE >> logs/fogbank.log
