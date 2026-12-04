#!/usr/bin/env python3
"""Leave-one-environment-out selection on LVS (honest estimate when several variants were explored).

For each held-out world W in {Cabin, Forest, Temple}: pick the variant with the best mean success-AUC on the
other two worlds (all fog levels, all runs), then report that variant's score on W. Also prints every
variant's per-world / per-fog-level means. Reads results/LVS_*/per_run.csv (run evaluate.py first).
Usage: select_cv.py droid candA candA_gs candB candB_gs ...   (first = reference baseline)
"""
import glob
import sys

import pandas as pd

V = sys.argv[1:]
D = pd.concat([pd.read_csv(f).assign(seq=f.split("/")[1]) for f in glob.glob("results/LVS_*/per_run.csv") if "__" not in f])
D = D[D.method.isin(V)]
D["world"] = D.seq.str.extract(r"LVS_(Cabin|Forest|Temple)")[0]
D["level"] = D.seq.str.split("_").str[-1]
for metric in ["success_auc", "success_auc_robust"]:
    print(f"\n### {metric}: per world (mean over fog levels, lengths, runs)")
    print(D.pivot_table(index="world", columns="method", values=metric, aggfunc="mean")[V].round(3).to_string())
    print(f"\n### {metric}: per fog level")
    print(D.pivot_table(index="level", columns="method", values=metric, aggfunc="mean").reindex(["none", "light", "mid", "dense"])[V].round(3).to_string())
    print(f"\n### {metric}: leave-one-world-out selection among {V[1:]}")
    tot_sel, tot_ref = [], []
    for w in ["Cabin", "Forest", "Temple"]:
        tr = D[D.world != w].groupby("method")[metric].mean()
        pick = tr[V[1:]].idxmax()
        te = D[D.world == w].groupby("method")[metric].mean()
        tot_sel.append(D[(D.world == w) & (D.method == pick)][metric].values)
        tot_ref.append(D[(D.world == w) & (D.method == V[0])][metric].values)
        print(f"  held-out {w:6s}: picked {pick:12s} -> {te[pick]:.3f}   {V[0]} {te[V[0]]:.3f}")
    import numpy as np
    print(f"  LOWO overall: selected {np.concatenate(tot_sel).mean():.3f}  vs {V[0]} {np.concatenate(tot_ref).mean():.3f}")
