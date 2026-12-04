#!/usr/bin/env python3
"""In-interval GT accuracy for the report: writes ../docs/report/ingap.json {seq|method: [median_m, share<1m]}"""
import json, sys, numpy as np
from common import RESULTS, SeqInput, read_tum
from evaluate import key, umeyama
res = {}
for seq in ["SmokeRoom_s2", "SmokeRoom_s1"]:
    gt = SeqInput.load(seq).gt(); Gk = dict(zip(key(gt[:, 0]), gt[:, 1:4]))
    for m in sys.argv[1:]:
        out = []
        for r in ["run_01", "run_02", "run_03"]:
            f = RESULTS / seq / m / r
            if not (f / "trajectory_final.txt").exists(): continue
            meta = json.loads((f / "run_meta.json").read_text()); V = meta.get("gap_blend") or meta.get("bridge", {}).get("V")
            if not V: continue
            t, X, _ = read_tum(f / "trajectory_final.txt"); ks = key(t); sel = np.array([k in Gk for k in ks]); idx = np.flatnonzero(sel)
            G = np.stack([Gk[k] for k in ks[sel]]); c, R, tr = umeyama(X[sel], G); e = np.linalg.norm(c * X[sel] @ R.T + tr - G, axis=1)
            ing = (idx >= V[0]) & (idx <= V[1])
            if ing.any(): out.append((float(np.median(e[ing])), float(np.mean(e[ing] < 1))))
        if out: res[f"{seq}|{m}"] = [float(np.mean([o[0] for o in out])), float(np.mean([o[1] for o in out])), len(out)]
json.dump(res, open("../docs/report/ingap.json", "w"), indent=1); print(res)
