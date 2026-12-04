import json, sys
from pathlib import Path
run = sys.argv[1]
c = json.load(open(f"/scratch/hanvitha/SLAM_Benchmark/scatterfeat/runs/{run}/trust_calibration.json"))
voc = Path("/scratch/hanvitha/SLAM_Benchmark/scatterfeat/vocab") / f"{run.replace('rsa', '')}.yml.gz"  # rsa keeps v5 descriptors
line = f"export TG_TAU={c['tau']} TG_MP_MIN_TRUST={c['tau']} TG_KF_MIN_TRUSTED={c['kf_min']} TG_WEIGHT=1 ROVER_TG=1"
if voc.exists():
    line += f" ROVER_VOC={voc}"
print(line)
