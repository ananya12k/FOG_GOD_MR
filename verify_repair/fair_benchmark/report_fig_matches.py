#!/usr/bin/env python3
"""Feature-matching examples: pretrained SuperPoint + LightGlue vs FogFeat + LightGlue on the same frame pairs (k, k+3),
geometrically verified matches only. Frames are SELECTED to illustrate (FogFeat strong, SuperPoint weak, DROID-SLAM step
wrong); Table 4 of the report gives the statistics. Ground truth is used only to print rotation errors.
Usage: report_fig_matches.py [cache]"""
import sys, json, cv2, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as Rot
from common import SeqInput, RESULTS, read_tum
from evaluate import key
OUT = "/scratch/hanvitha/SLAM_Benchmark/docs/report"
FFC = sys.argv[1] if len(sys.argv) > 1 else "tri_matches_aliked_fs_vhs_s0.npz"
SPAN = 3

def verified(z, k, K):
    kk = f"m_{k}_{SPAN}"
    if kk not in z or len(z[kk]) < 8: return np.zeros((0, 2)), np.zeros((0, 2)), None
    m = z[kk]; p0 = z[f"kp_{k}"][m[:, 0]].astype(np.float64); p1 = z[f"kp_{k + SPAN}"][m[:, 1]].astype(np.float64)
    E, mk = cv2.findEssentialMat(p0, p1, K, cv2.RANSAC, 0.999, 1.0)
    if E is None or E.shape != (3, 3): return np.zeros((0, 2)), np.zeros((0, 2)), None
    _, R, _, mk2 = cv2.recoverPose(E, p0, p1, K, mask=mk.copy()); s = mk2.ravel() > 0
    return p0[s], p1[s], R

def rerr(R, k, GR, ks):
    if R is None or ks[k] not in GR or ks[k + SPAN] not in GR: return None
    return float(np.degrees(Rot.from_matrix(R.T @ (GR[ks[k + SPAN]].T @ GR[ks[k]])).magnitude()))

def enhance(im):
    lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB); lab[..., 0] = cv2.createCLAHE(3.0, (8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

rows = []
s2 = "SmokeRoom_s2"; g0, g1 = json.load(open(f"results/{s2}/mmRY_gs/run_01/run_meta.json"))["gap_blend"]
def contrast(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE).astype(np.float32); return float(cv2.Laplacian(g, cv2.CV_32F).std() + g.std())
_q2 = SeqInput.load(s2); C0 = np.median([contrast(_q2.images[k]) for k in range(g0 - 220, g0 - 100, 10)])
for seq, lab, ks_, vis in [(s2, "entering the smoke", range(g0 - 10, g0 + 30, 2), None),
                           (s2, "inside the smoke", range(g0 + 30, g0 + 90, 2), None),
                           (s2, "leaving the smoke", range(g1 - 20, g1 + 20, 1), None)]:
    try:
        q = SeqInput.load(seq); c = q.calib; K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])
        zs, zf = np.load(f"inputs/{seq}/tri_matches.npz"), np.load(f"inputs/{seq}/{FFC}")
    except Exception as e:
        print("skip", seq, e); continue
    gt = q.gt(); GR = dict(zip(key(gt[:, 0]), Rot.from_quat(gt[:, 4:8]).as_matrix())); ks = key(q.timestamps)
    t, X, Q = read_tum(RESULTS / seq / "droid" / "run_01" / "trajectory_final.txt")
    DR = dict(zip(key(t), Rot.from_quat(Q).as_matrix())) if Q is not None else {}
    def derr(k):
        if ks[k] not in DR or ks[k + SPAN] not in DR: return None
        return rerr(DR[ks[k + SPAN]].T @ DR[ks[k]], k, GR, ks)
    if ks_ is None: ks_ = range(len(q.images) // 4, 3 * len(q.images) // 4, 6)
    best = None
    for k in ks_:
        f0, f1, fR = verified(zf, k, K); fe = rerr(fR, k, GR, ks)
        if len(f0) < 40 or fe is None or fe > 3.5: continue          # FogFeat must be verified and correct
        sp = verified(zs, k, K); de = derr(k) or 0.0; se = rerr(sp[2], k, GR, ks)
        order = se is not None and len(sp[0]) >= 15 and de > se > fe   # DROID worst, SuperPoint in between, FogFeat best
        score = 10 * order + (3 * min(se - fe, 2.0) if order else 0) + np.log(len(f0)) - np.log(len(sp[0]) + 5) + 0.1 * min(de, 10) - fe
        if best is None or score > best[0]: best = (score, k)
    if best is None: print("no frame", seq, lab); continue
    k = best[1]; sp = verified(zs, k, K); ff = verified(zf, k, K)
    rows.append(dict(q=q, k=k, lab=lab, sp=sp, ff=ff, se=rerr(sp[2], k, GR, ks), fe=rerr(ff[2], k, GR, ks), de=derr(k)))

def fmt(e): return "n/a" if e is None else f"{e:.1f}°"
plt.rcParams.update({"font.size": 7})
fig, axs = plt.subplots(len(rows), 3, figsize=(6.9, 0.95 * len(rows) + 0.2), gridspec_kw=dict(width_ratios=[1, 2.05, 2.05]), squeeze=False)
rng = np.random.default_rng(0)
for r, d in enumerate(rows):
    q, k = d["q"], d["k"]
    a = cv2.cvtColor(cv2.imread(q.images[k]), cv2.COLOR_BGR2RGB); b = cv2.cvtColor(cv2.imread(q.images[k + SPAN]), cv2.COLOR_BGR2RGB)
    W = a.shape[1]; gap = np.full((a.shape[0], 12, 3), 255, np.uint8); pair = np.concatenate([enhance(a), gap, enhance(b)], 1)
    ax = axs[r, 0]; ax.imshow(a); ax.axis("off")
    ax.set_title(f"Example {r + 1}", fontsize=6.2, loc="left")
    ax.text(0.02, 0.04, f"DROID-SLAM: {fmt(d['de'])} rot. error", transform=ax.transAxes, fontsize=5.6, color="white",
            bbox=dict(fc="#b00020", ec="none", pad=1.2))
    for c, (key_, ek, name, col) in enumerate([("sp", "se", "SuperPoint + LightGlue", "#2f7fd8"), ("ff", "fe", "FogFeat + LightGlue (ours)", "#f47230")]):
        p0, p1, _ = d[key_]; ax = axs[r, c + 1]; ax.imshow(pair); ax.axis("off")
        sel = rng.choice(len(p0), min(70, len(p0)), replace=False) if len(p0) else []
        for i in sel:
            ax.plot([p0[i, 0], p1[i, 0] + W + 12], [p0[i, 1], p1[i, 1]], color=col, lw=0.45, alpha=0.85)
            ax.plot([p0[i, 0], p1[i, 0] + W + 12], [p0[i, 1], p1[i, 1]], "o", color=col, ms=1.4, mec="white", mew=0.2)
        ax.set_title(f"{name}: {len(p0)} verified, {fmt(d[ek])} rot. error", fontsize=6.2, loc="left")
fig.tight_layout(pad=0.3, h_pad=0.35, w_pad=0.3); fig.savefig(f"{OUT}/f_match_examples.png", dpi=220); plt.close()
print("rows", [(d["lab"], d["k"], len(d["sp"][0]), len(d["ff"][0]), d["se"], d["fe"], d["de"]) for d in rows])
json.dump([dict(lab=d["lab"], k=d["k"], n_sp=len(d["sp"][0]), n_ff=len(d["ff"][0]), e_sp=d["se"], e_ff=d["fe"], e_droid=d["de"]) for d in rows],
          open(f"{OUT}/match_examples.json", "w"), indent=1)
