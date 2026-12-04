#!/usr/bin/env python3
"""Scale transfer THROUGH the obscured interval, without any revisit (our module; image-only, no GT).

GapSLAM's blind interval V is defined by what the pretrained detector can verify. The fog-distilled detector
(FogFeat) still verifies most frames inside V, and its frame-triplet baseline ratios observe the LOG-SCALE CHANGE
of the trajectory across V. We estimate a log-scale field c over a window W = V +- 5 s from those observations only
(Cauchy IRLS data term, Huber smoothness that admits jumps, c = 0 before W), and rescale the trajectory's steps by
exp(c); steps after W inherit the total change, so the post-gap segment is re-scaled without seeing it twice.
Safety (model selection): the observations are split into two independent halves (alternating triplets); the total
change across V must agree between the halves (|diff| < log 1.5), the evidence must cover >= 60% of V's steps,
and the change must be significant (|total| > log 1.3). Otherwise the input is passed through unchanged.
Usage: gap_scale.py --seq S --run run_01 --src ffY --name ffYt [--evid decF]
"""
import argparse, json
import numpy as np
from common import RESULTS, SeqInput, read_tum
from scale_field import solve
from verified_repair import unobserved_interval

def field(X, O, lo, hi):
    o = O[(O[:, 0] >= lo) & (O[:, 2] <= hi)]
    c, n = solve(X, o, lam=4.0, s=0.1, delta=0.05)
    return c, n, o

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True); ap.add_argument("--run", default="run_01")
    ap.add_argument("--src", default="ffY"); ap.add_argument("--name", default="ffYt"); ap.add_argument("--evid", default="decF")
    a = ap.parse_args()
    q = SeqInput.load(a.seq); src = RESULTS / a.seq / a.src / a.run
    t, X, Q = read_tum(src / "trajectory_final.txt")
    O = np.load(q.root / f"verified_ratios_{a.evid}.npy")
    V = unobserved_interval(q); info = dict(applied=False)
    Xn = X
    if V is not None:
        g0, g1, _ = V; fps = 1.0 / np.median(np.diff(q.timestamps)); m = int(round(5 * fps))
        lo, hi = max(0, g0 - m), min(len(X) - 1, g1 + m)
        c, n, o = field(X, O, lo, hi)
        cov = set()
        for i, _, k in o[(o[:, 0] >= g0) & (o[:, 2] <= g1)][:, :3]: cov.update(range(int(i), int(k)))
        cov = len(cov) / max(1, g1 - g0)
        ca, _, _ = field(X, o[0::2], lo, hi); cb, _, _ = field(X, o[1::2], lo, hi)
        tot = lambda cc: float(np.mean(cc[min(hi, len(cc) - 1) - m // 2: min(hi, len(cc) - 1)]) - np.mean(cc[lo: lo + m // 2]))
        T, Ta, Tb = tot(c), tot(ca), tot(cb)
        ok = cov >= 0.6 and abs(Ta - Tb) < np.log(1.5) and abs(T) > np.log(1.3)
        info.update(V=[int(g0), int(g1)], window=[int(lo), int(hi)], n_obs=int(n), coverage=round(cov, 3),
                    total_log_scale=round(T, 3), halves=[round(Ta, 3), round(Tb, 3)], applied=bool(ok))
        if ok:
            steps = np.diff(X, axis=0) * np.exp(c)[:, None]
            Xn = np.vstack([X[:1], X[:1] + np.cumsum(steps, axis=0)])
    out = RESULTS / a.seq / a.name / a.run; out.mkdir(parents=True, exist_ok=True)
    with open(out / "trajectory_final.txt", "w") as f:
        for ti, x, qq in zip(t, Xn, Q):
            f.write(f"{ti:.6f} {x[0]:.6f} {x[1]:.6f} {x[2]:.6f} {qq[0]:.8f} {qq[1]:.8f} {qq[2]:.8f} {qq[3]:.8f}\n")
    meta = json.loads((src / "run_meta.json").read_text()); meta.update(method=a.name, base=str(src), gap_scale=info)
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1))
    import shutil
    if (src / "frame_stats.csv").exists(): shutil.copy(src / "frame_stats.csv", out / "frame_stats.csv")
    print(a.seq, a.run, info, flush=True)

if __name__ == "__main__":
    main()
