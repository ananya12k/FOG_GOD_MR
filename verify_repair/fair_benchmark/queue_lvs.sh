#!/bin/bash
# LVS (Unity-rendered fog): ORIGINAL baselines + ours, 3 runs; starts after download completes
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
until grep -q "^done" /scratch/hanvitha/SLAM_Benchmark/LVS_Fog/dl2.log; do sleep 30; done
$P prepare_lvs.py > logs/prepare_lvs.log 2>&1
# validate pose conversion on the fog-free sequence before anything else
$P run_method.py --method droid --seq LVS_CabinShort_none --run 1 --gpu 0 >> logs/lvs.log 2>&1
$P - > logs/lvs_validate.log 2>&1 <<'PY'
import numpy as np
from scipy.spatial.transform import Rotation as R
from common import SeqInput, read_tum, RESULTS
s=SeqInput.load("LVS_CabinShort_none"); gt=s.gt(); t,x,q=read_tum(RESULTS/"LVS_CabinShort_none/droid/run_01/trajectory_final.txt")
Rg=R.from_quat(gt[:,4:8]); Re=R.from_quat(q); e=[]
for i in range(0,len(t)-5,2):
    e.append(np.degrees(((Rg[i].inv()*Rg[i+5]).inv()*(Re[i].inv()*Re[i+5])).magnitude()))
m=float(np.median(e)); print("median relative-rotation disagreement deg", m); print("VALID" if m<5 else "INVALID")
PY
grep -q VALID logs/lvs_validate.log && ! grep -q INVALID logs/lvs_validate.log || { echo "pose conversion invalid; stopping" >> logs/lvs.log; exit 1; }
SEQS=$(ls -d inputs/LVS_*_* | xargs -n1 basename)
done_run() { grep -q '"status": "completed"\|"status": "failed_rc-11"' results/$2/$1/run_0$3/run_meta.json 2>/dev/null; }
chain() { m=$1; g=$2; for s in $SEQS; do for r in 1 2 3; do done_run $m $s $r || $P run_method.py --method $m --seq $s --run $r --gpu $g >> logs/lvs.log 2>&1; done; done; }
chain orb 0 & chain droid 1 & chain rover 2 & wait
for s in $SEQS; do CUDA_VISIBLE_DEVICES=0 $P verifiability.py $s > logs/verif_$s.log 2>&1; for r in run_01 run_02 run_03; do CUDA_VISIBLE_DEVICES=0 $P gap_reanchor.py --seq $s --run $r --name gapslam_geo > logs/geo_${s}_${r}.log 2>&1; done; done
echo LVS_DONE >> logs/lvs.log
