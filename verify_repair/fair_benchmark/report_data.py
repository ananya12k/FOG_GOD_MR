#!/usr/bin/env python3
"""Collects every number and figure for docs/report (re-runnable). Writes docs/report/data.json + figures."""
import glob, json, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as Rot
from common import RESULTS, SeqInput, read_tum
from evaluate import key, umeyama
OUT = "/scratch/hanvitha/SLAM_Benchmark/docs/report"
import os
FF = os.environ.get("REPORT_FF", "fs_vhs_s0Y_gs")
C = {"droid": "#8c8c8c", "orb": "#b9a27a", "rover": "#7fae8f", "mmRY_gs": "#257de0", FF: "#f47230"}
D = pd.concat([pd.read_csv(f).assign(seq=f.split("/")[1]) for f in glob.glob("results/*/per_run.csv") if "__" not in f])
D["lvs"] = D.seq.str.startswith("LVS_")
L = D[D.lvs].copy(); L["level"] = L.seq.str.split("_").str[-1]; L["world"] = L.seq.str.extract(r"LVS_(Cabin|Forest|Temple)")[0]
S = D[~D.lvs]
data = {}

def lvs_table(methods, metric="success_auc"):
    t = L[L.method.isin(methods)].pivot_table(index="level", columns="method", values=metric).reindex(["none", "light", "mid", "dense"])
    t.loc["all"] = L[L.method.isin(methods)].groupby("method")[metric].mean()
    return {m: {lv: (round(float(t.loc[lv, m]), 3) if m in t and not np.isnan(t.loc[lv, m]) else None) for lv in t.index} for m in methods}

def paired(v, ref="droid", level=None, metric="success_auc"):
    P = L.pivot_table(index=["seq", "run"], columns="method", values=metric)
    if v not in P: return None
    lv = P.reset_index().seq.str.split("_").str[-1].values
    msk = np.ones(len(P), bool) if level is None else (lv == level)
    d = (P[v] - P[ref])[msk].dropna(); nz = d[d.abs() > 1e-4]
    return dict(n=int(len(d)), mean=round(float(d.mean()), 3), W=int((nz > 0).sum()), L=int((nz < 0).sum()),
                p=float(wilcoxon(nz).pvalue) if len(nz) > 5 else None)

LV = ["droid", "mmRY_gs", "mmRY", "fs_vhs_s0Y", "fs_vhs_s0Y_gs", "fs_vhs_s0O_gs", "fs_vhs_s1Y_gs", "fs_dhs_s0Y_gs", "fs_vhs_s1O_gs", "fs_dhs_s0O_gs", "ffY_gs", "ffY_s1_gs", "ffY_s2_gs", "ffE_gs", "alY_gs", "ffoY_gs", "ffLo_gs", "ffLY_gs",
      "candD_gs", "dfY_gs", "dfgdroid", "vgr", "candA", "candC", "candD", "mmD", "mmR"]
data["lvs_lsq"] = lvs_table([m for m in LV if m in set(L.method)])
data["lvs_rob"] = lvs_table([m for m in LV if m in set(L.method)], "success_auc_robust")
data["lvs_runs"] = L.groupby("method").size().to_dict()
data["paired"] = {f"{v}|{lvl}|{mt}": paired(v, level=lvl, metric=mt) for v in LV if v in set(L.method) and v != "droid"
                  for lvl in [None, "dense"] for mt in ["success_auc", "success_auc_robust"]}
data["paired_vs_mmRY"] = {f"{v}|{lvl}": paired(v, ref="mmRY_gs", level=lvl) for v in [FF, "fs_vhs_s0O_gs", "alY_gs", "fs_vhs_s1Y_gs", "fs_dhs_s0Y_gs"] if v in set(L.method) for lvl in [None, "dense"]}
T = L.pivot_table(index="seq", columns="method", values="success_auc")
data["lvs_perseq"] = {m: {s: round(float(v), 3) for s, v in T[m].dropna().items()} for m in ["droid", "mmRY_gs", FF, "fs_vhs_s0O_gs", "alY_gs", "fs_vhs_s1Y_gs", "fs_dhs_s0Y_gs"] if m in T}
SM = ["droid", "orb", "rover", "mmRY_gs", FF, "fs_vhs_s0O_gs", "fs_vhs_s0Y", "fs_vhs_s0Yt", "fs_vhs_s1Y_gs", "fs_dhs_s0Y_gs", "ffY_gs", "alY_gs", "ffoY_gs", "ffLo_gs", "ffLY_gs", "mmRY", "ffY", "ffYn", "mmRYn"]
for mt in ["success_auc", "success_auc_robust", "success_1m_clear", "success_1m_smoke", "success_1m_dense", "completeness"]:
    t = S[S.method.isin(SM)].pivot_table(index="seq", columns="method", values=mt)
    data[f"subt_{mt}"] = {m: {s: round(float(v), 3) for s, v in t[m].dropna().items()} for m in t}
data["subt_runs"] = S[S.method.isin(SM)].groupby(["seq", "method"]).size().unstack().fillna(0).astype(int).to_dict()
fired = {}
for m in [FF, "mmRY_gs"]:
    n = a = 0
    for f in glob.glob(f"results/LVS_*/{m}/run_0*/run_meta.json"):
        if "__" in f: continue
        n += 1; a += "gap_blend" in json.load(open(f))
    fired[m] = [a, n]
data["gs_fired_lvs"] = fired
json.dump(data, open(f"{OUT}/data.json", "w"), indent=1)

# ---------- figures
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
# F1: LVS by fog level
fig, ax = plt.subplots(figsize=(6.4, 2.3)); lv = ["none", "light", "mid", "dense", "all"]
ms = [("droid", "DROID-SLAM"), ("mmRY_gs", "Ours, training-free"), (FF, "Ours, FogFeat")]
ms = [x for x in ms if x[0] in data["lvs_lsq"]]
for i, (m, lab) in enumerate(ms):
    v = [data["lvs_lsq"][m][l] for l in lv]; x = np.arange(5) + (i - 1) * 0.26
    b = ax.bar(x, v, 0.24, color=C[m], label=lab)
    for xx, vv in zip(x, v): ax.text(xx, vv + 0.01, f"{vv:.2f}", ha="center", fontsize=6)
ax.set_xticks(range(5)); ax.set_xticklabels(["no fog", "light", "mid", "dense", "all"]); ax.set_ylim(0.5, 1.0)
ax.set_ylabel("success-AUC"); ax.legend(ncol=3, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.18))
fig.tight_layout(); fig.savefig(f"{OUT}/f_lvs_levels.png", dpi=200); plt.close()
# F2: per-sequence delta vs DROID (LVS), sorted
_FF = FF if FF in T else "mmRY_gs"
d = (T[_FF] - T["droid"]).sort_values(); d2 = (T["mmRY_gs"] - T["droid"]).reindex(d.index)
fig, ax = plt.subplots(figsize=(6.4, 2.2)); x = np.arange(len(d))
ax.bar(x - 0.2, d2.values, 0.4, color=C["mmRY_gs"], label="training-free"); ax.bar(x + 0.2, d.values, 0.4, color=C[FF], label="FogFeat" if FF in T else "FogFeat (pending)")
ax.axhline(0, color="#444", lw=0.6); ax.set_xticks([]); ax.set_xlabel("36 LVS sequences, sorted by FogFeat gain")
ax.set_ylabel("Δ success-AUC vs DROID"); ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(f"{OUT}/f_lvs_perseq.png", dpi=200); plt.close()
# F3: SubT bars
seqs = ["SmokeRoom_s1", "SmokeRoom_s2", "SmokeRoomA_s2"]; ms = [("droid", "DROID"), ("orb", "ORB-SLAM3"), ("rover", "Rover-SLAM"), ("mmRY_gs", "Ours, training-free"), (FF, "Ours, FogFeat")]
fig, ax = plt.subplots(figsize=(6.4, 2.2))
for i, (m, lab) in enumerate(ms):
    v = [data["subt_success_auc"].get(m, {}).get(s, np.nan) for s in seqs]; x = np.arange(3) + (i - 2) * 0.16
    ax.bar(x, v, 0.15, color=C[m], label=lab)
    for xx, vv in zip(x, v): ax.text(xx, (0 if np.isnan(vv) else vv) + 0.015, f"{vv:.2f}", ha="center", fontsize=5.5)
ax.set_xticks(range(3)); ax.set_xticklabels(["SmokeRoom s1", "SmokeRoom s2", "SmokeRoom fold A"]); ax.set_ylim(0, 1.05)
ax.set_ylabel("success-AUC"); ax.legend(ncol=5, fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.2))
fig.tight_layout(); fig.savefig(f"{OUT}/f_subt.png", dpi=200); plt.close()
print("ok", {k: len(v) for k, v in data.items() if isinstance(v, dict)})
