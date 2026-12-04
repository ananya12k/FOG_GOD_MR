#!/usr/bin/env python3
"""Decision report for the dense-fog stage: per-level means, leave-one-world-out selection, paired Wilcoxon
tests vs DROID (all and dense), worst-sequence deltas. Usage: dense_report.py droid v1 v2 ..."""
import glob
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

V = sys.argv[1:]
D = pd.concat([pd.read_csv(f).assign(seq=f.split("/")[1]) for f in glob.glob("results/LVS_*/per_run.csv") if "__" not in f])
D = D[D.method.isin(V)]
D["world"] = D.seq.str.extract(r"LVS_(Cabin|Forest|Temple)")[0]
D["level"] = D.seq.str.split("_").str[-1]
n = D.groupby("method").size()
print("runs per method:", n.to_dict())
for metric in ["success_auc", "success_auc_robust"]:
    print(f"\n=== {metric}")
    t = D.pivot_table(index="level", columns="method", values=metric, aggfunc="mean").reindex(["none", "light", "mid", "dense"])[V]
    t.loc["all"] = D.groupby("method")[metric].mean()[V]
    print(t.round(3).to_string())
    P = D.pivot_table(index=["seq", "run"], columns="method", values=metric)
    lv = P.reset_index().seq.str.split("_").str[-1].values
    for v in V[1:]:
        for name, mask in [("all", np.ones(len(P), bool)), ("dense", lv == "dense")]:
            d = (P[v] - P[V[0]])[mask].dropna(); nz = d[d.abs() > 1e-4]
            p = wilcoxon(nz).pvalue if len(nz) > 5 else np.nan
            print(f"  {v:8s} vs {V[0]} [{name:5s}]: mean {d.mean():+.3f}  W/L {int((nz > 0).sum())}/{int((nz < 0).sum())}  p={p:.4f}")
    sel, ref, seld = [], [], []
    for w in ["Cabin", "Forest", "Temple"]:
        pick = D[D.world != w].groupby("method")[metric].mean()[V[1:]].idxmax()
        x = D[(D.world == w) & (D.method == pick)]
        sel.append(x[metric].values); seld.append(x[x.level == "dense"][metric].values)
        ref.append(D[(D.world == w) & (D.method == V[0])][metric].values)
        print(f"  LOWO held-out {w:6s}: picked {pick}")
    refd = D[(D.method == V[0]) & (D.level == "dense")][metric].mean()
    print(f"  LOWO overall {np.concatenate(sel).mean():.3f} vs {V[0]} {np.concatenate(ref).mean():.3f} | LOWO dense {np.concatenate(seld).mean():.3f} vs {refd:.3f}")
T = D.pivot_table(index="seq", columns="method", values="success_auc", aggfunc="mean")
for v in V[1:]:
    d = T[v] - T[V[0]]
    print(f"worst seq {v}: {d.min():+.3f} ({d.idxmin()})")
