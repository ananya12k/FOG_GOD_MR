#!/usr/bin/env python3
"""GT evaluation of in-interval accuracy: median position error inside V and share within 1 m, after the same
Sim(3) LSQ alignment as the metric. Usage: ingap_eval.py SEQ methodA methodB ..."""
import sys, json, numpy as np
from common import RESULTS, SeqInput, read_tum
from evaluate import key, umeyama
seq = sys.argv[1]; q = SeqInput.load(seq); gt = q.gt(); Gk = dict(zip(key(gt[:, 0]), gt[:, 1:4]))
for m in sys.argv[2:]:
    out = []
    for r in ["run_01", "run_02", "run_03"]:
        f = RESULTS / seq / m / r
        if not (f / "trajectory_final.txt").exists(): continue
        meta = json.loads((f / "run_meta.json").read_text()); V = meta.get("gap_blend") or meta.get("bridge", {}).get("V")
        t, X, _ = read_tum(f / "trajectory_final.txt"); ks = key(t); sel = np.array([k in Gk for k in ks]); idx = np.flatnonzero(sel)
        G = np.stack([Gk[k] for k in ks[sel]]); c, R, tr = umeyama(X[sel], G); A = c * X[sel] @ R.T + tr; e = np.linalg.norm(A - G, axis=1)
        ing = (idx >= V[0]) & (idx <= V[1]) if V else np.zeros(len(idx), bool)
        out.append((np.median(e[ing]) if ing.any() else np.nan, np.mean(e[ing] < 1) if ing.any() else np.nan, np.mean(e < 1)))
    o = np.array(out); print(f"{seq} {m:22s} in-gap median {np.nanmean(o[:,0]):.2f} m | in-gap <1m {np.nanmean(o[:,1]):.2f} | all <1m {np.mean(o[:,2]):.3f}  (runs {len(o)})")
