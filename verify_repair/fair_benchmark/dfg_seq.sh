#!/bin/bash
# our method with the learned defogging front-end, one sequence:
#  dfgdroid : unmodified DROID on our defogged frames (ablation)
#  dfY      : + verified repair (same evidence as ffY: pretrained SP + FogFeat-ALIKED on RAW frames; DISK held out)
#  dfY_gs   : + GapSLAM
cd /scratch/hanvitha/SLAM_Benchmark/fair_benchmark
P=/scratch/hanvitha/SLAM_Benchmark/envs/feat/bin/python
s=$1
for r in 1 2 3; do until [ -f results/${s}__dfg/droid/run_0$r/run_meta.json ]; do sleep 20; done; done
for r in 1 2 3; do
  d=results/$s/dfgdroid/run_0$r; mkdir -p $d
  cp results/${s}__dfg/droid/run_0$r/* $d/ 2>/dev/null
  $P - $d <<'PY'
import json, sys
p = sys.argv[1] + "/run_meta.json"; m = json.load(open(p)); m.update(method="dfgdroid", note="unmodified DROID on our DefogNet frames"); json.dump(m, open(p, "w"), indent=1)
PY
done
./run_variant.sh dfY $s --src dfgdroid --order sgs --hybrid --validate --evid decF --val disk --exclude-post
$P evaluate.py --seq $s > logs/dfg_eval_$s.log 2>&1
echo "seqdone $s $(date +%T)" >> logs/dfg_done.log
