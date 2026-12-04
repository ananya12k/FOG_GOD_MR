#!/usr/bin/env python3
"""Fig: verified correspondences inside REAL smoke (SmokeRoom s2), per detector: inliers (k vs k+3) over time,
and a qualitative example frame pair inside the blind interval. GT used only for the rotation-error column."""
import json, cv2, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as Rot
from common import SeqInput
from evaluate import key
OUT = "/scratch/hanvitha/SLAM_Benchmark/docs/report"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
CACHES = [("tri_matches.npz", "SuperPoint (pretrained)", "#7a7a7a"), ("tri_matches_aliked.npz", "ALIKED (pretrained)", "#257de0"),
          ("tri_matches_aliked_fs_vhs_s0.npz", "FogFeat (ours)", "#f47230")]
res = {}
for seq in ["SmokeRoom_s2", "SmokeRoom_s1"]:
    q = SeqInput.load(seq); c = q.calib; K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])
    g0, g1 = json.load(open(f"results/{seq}/mmRY_gs/run_01/run_meta.json"))["gap_blend"]
    gt = q.gt(); GR = dict(zip(key(gt[:, 0]), Rot.from_quat(gt[:, 4:8]).as_matrix())); ks = key(q.timestamps)
    lo, hi = max(0, g0 - 300), min(len(q.images) - 4, g1 + 300)
    res[seq] = {"g": [g0, g1], "range": [lo, hi]}
    for cf, lab, col in CACHES:
        z = np.load(f"inputs/{seq}/{cf}"); inl, masks, rerr = [], {}, []
        for k in range(lo, hi):
            if f"m_{k}_3" not in z or len(z[f"m_{k}_3"]) < 8: inl.append(0); continue
            m = z[f"m_{k}_3"]; p0 = z[f"kp_{k}"][m[:, 0]].astype(np.float64); p1 = z[f"kp_{k+3}"][m[:, 1]].astype(np.float64)
            E, mk = cv2.findEssentialMat(p0, p1, K, cv2.RANSAC, 0.999, 1.0)
            if E is None or E.shape != (3, 3): inl.append(0); continue
            n, R, t, mk2 = cv2.recoverPose(E, p0, p1, K, mask=mk.copy()); inl.append(int(mk2.sum()))
            if g0 <= k <= g1:
                masks[k] = (p0[mk2.ravel() > 0], p1[mk2.ravel() > 0])
                if mk2.sum() >= 15 and ks[k] in GR and ks[k + 3] in GR:
                    rerr.append(float(np.degrees(Rot.from_matrix(R.T @ (GR[ks[k + 3]].T @ GR[ks[k]])).magnitude())))
        res[seq][cf] = {"inl": inl, "masks": masks, "rerr": rerr}
# time series figure (s2) + summary
fig, ax = plt.subplots(figsize=(6.6, 2.1)); seq = "SmokeRoom_s2"; lo, hi = res[seq]["range"]; g0, g1 = res[seq]["g"]
ax.axvspan(g0, g1, color="#fde3d3", lw=0)
for cf, lab, col in CACHES:
    y = np.convolve(res[seq][cf]["inl"], np.ones(9) / 9, mode="same"); ax.plot(range(lo, hi), y, color=col, lw=1, label=lab)
ax.axhline(30, color="#444", lw=0.6, ls="--"); ax.text(lo + 5, 33, "verification threshold (30)", fontsize=6)
ax.set_yscale("symlog", linthresh=10); ax.set_ylim(0, 1500); ax.set_xlabel("frame (shaded: blind interval for SuperPoint)"); ax.set_ylabel("verified inliers, k vs k+3")
ax.legend(fontsize=6.5, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.17))
fig.tight_layout(); fig.savefig(f"{OUT}/f_smoke_inliers.png", dpi=200); plt.close()
# qualitative: a frame in the middle of the gap where FogFeat verifies
seq = "SmokeRoom_s2"; q = SeqInput.load(seq); g0, g1 = res[seq]["g"]
cands = [k for k in res[seq][CACHES[2][0]]["masks"] if abs(k - (g0 + g1) // 2) < 60]
k = sorted(cands, key=lambda k: -len(res[seq][CACHES[2][0]]["masks"][k][0]))[len(cands) // 2] if cands else (g0 + g1) // 2
fig, axs = plt.subplots(1, 3, figsize=(6.8, 1.6))
for a, (cf, lab, col) in zip(axs, CACHES):
    im = cv2.cvtColor(cv2.imread(q.images[k]), cv2.COLOR_BGR2RGB); a.imshow(im); a.axis("off")
    mm = res[seq][cf]["masks"].get(k)
    n = 0
    if mm is not None:
        p0, p1 = mm; n = len(p0)
        for a0, b0 in zip(p0, p1): a.plot([a0[0], b0[0]], [a0[1], b0[1]], color=col, lw=0.6); a.plot(b0[0], b0[1], ".", color=col, ms=1.5)
    a.set_title(f"{lab}: {n} verified", fontsize=7)
fig.tight_layout(); fig.savefig(f"{OUT}/f_smoke_matches.png", dpi=200); plt.close()
summ = {}
for seq in res:
    g0, g1 = res[seq]["g"]; lo = res[seq]["range"][0]
    for cf, lab, col in CACHES:
        x = np.array(res[seq][cf]["inl"][g0 - lo:g1 - lo + 1]); summ[f"{seq}|{lab}"] = dict(rot_med=round(float(np.median(res[seq][cf]['rerr'])), 2) if res[seq][cf]['rerr'] else None, frac30=round(float(np.mean(x >= 30)), 2), frac15=round(float(np.mean(x >= 15)), 2), med=float(np.median(x)), mean=round(float(x.mean()), 1))
        y = np.array(res[seq][cf]["inl"][:g0 - lo] + res[seq][cf]["inl"][g1 - lo + 1:])   # clear frames either side of V
        summ[f"{seq}|{lab}|clear"] = dict(frac30=round(float(np.mean(y >= 30)), 2), med=float(np.median(y)), mean=round(float(y.mean()), 1))
json.dump(dict(summary=summ, example_frame=int(k)), open(f"{OUT}/smoke_evidence.json", "w"), indent=1); print(json.dumps(summ, indent=0)); print("frame", k)
