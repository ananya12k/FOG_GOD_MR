#!/usr/bin/env python3
"""Evidence-weighted bridging inside the obscured interval V (our module; image-only, no GT).

Inside V the tracker's motion is unusable, and the current output interpolates between the two anchored poses
(the last pose before V and the re-anchored first pose after V). Here the in-smoke motion is taken from FogFeat
instead: for each step k -> k+1 inside V we fit an essential matrix to the FogFeat matches (RANSAC + cheirality).
A step with >= MIN_INL inliers gives a relative rotation and a translation direction; other steps fall back to
the interpolated motion. The chained motion (uniform step length) is then bent to meet both anchored poses: the
rotation closure error is spread by slerp, the position closure error linearly. Poses keep the 'bridged' flag.
Usage: bridge_ev.py --seq S --run run_01 --src fs_vhs_s0Y_gs --name fs_vhs_s0Y_gsb --cache tri_matches_aliked_fs_vhs_s0.npz
"""
import argparse, json, shutil
import cv2, numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp
from common import RESULTS, SeqInput, read_tum
MIN_INL = 30

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True); ap.add_argument("--run", default="run_01")
    ap.add_argument("--src", required=True); ap.add_argument("--name", required=True); ap.add_argument("--cache", required=True)
    a = ap.parse_args()
    q = SeqInput.load(a.seq); src = RESULTS / a.seq / a.src / a.run
    meta = json.loads((src / "run_meta.json").read_text())
    t, P, Qt = read_tum(src / "trajectory_final.txt"); Rw = Rot.from_quat(Qt).as_matrix(); N = len(P)
    info = dict(applied=False)
    P2, R2 = P.copy(), Rw.copy()
    if "gap_blend" in meta:
        g0, g1 = meta["gap_blend"]; a0, a1 = g0 - 1, min(g1 + 1, N - 1)
        c = q.calib; K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])
        z = np.load(q.root / a.cache)
        L = a1 - a0
        dmean = (P[a1] - P[a0]) / L
        Rc, C = [Rw[a0]], [P[a0].copy()]; used = 0; evid = []
        for k in range(a0, a1):
            Rk = Rc[-1]; ok = False
            key_ = f"m_{k}_1"
            if key_ in z and len(z[key_]) >= MIN_INL:
                m = z[key_]; p0 = z[f"kp_{k}"][m[:, 0]].astype(np.float64); p1 = z[f"kp_{k+1}"][m[:, 1]].astype(np.float64)
                E, mk = cv2.findEssentialMat(p0, p1, K, cv2.RANSAC, 0.999, 1.0)
                if E is not None and E.shape == (3, 3):
                    n, Rr, tr, mk2 = cv2.recoverPose(E, p0, p1, K, mask=mk.copy())
                    if mk2.sum() >= MIN_INL:
                        Rn = Rk @ Rr.T                                   # cam-to-world of k+1
                        d = -(Rn @ tr.ravel()); d /= np.linalg.norm(d) + 1e-12   # centre of k+1 relative to k, world
                        step = d * np.linalg.norm(dmean); ok = True; used += 1
            if not ok:
                Rn = Rk @ (Rw[a0].T @ Rw[a0]) if False else Rk          # no evidence: no extra rotation
                step = dmean
            Rc.append(Rn); C.append(C[-1] + step); evid.append(ok)
        Rc, C = np.array(Rc), np.array(C)
        # bend to meet both anchors
        corr0 = np.eye(3); corr1 = R2[a1] @ Rc[-1].T
        sl = Slerp([0, 1], Rot.from_matrix(np.stack([corr0, corr1])))
        err = P2[a1] - C[-1]
        for i, k in enumerate(range(a0, a1 + 1)):
            u = i / L
            R2[k] = sl(u).as_matrix() @ Rc[i]
            P2[k] = C[i] + err * u
        R2[a1], P2[a1] = Rw[a1], P[a1]
        info = dict(applied=True, V=[int(g0), int(g1)], steps_with_evidence=used, steps=int(L),
                    closure_rot_deg=float(np.degrees(Rot.from_matrix(corr1).magnitude())), closure_pos=float(np.linalg.norm(err)))
    out = RESULTS / a.seq / a.name / a.run
    if out.exists(): shutil.rmtree(out)
    out.mkdir(parents=True)
    with open(out / "trajectory_final.txt", "w") as f:
        for ti, x, r_ in zip(t, P2, R2):
            qq = Rot.from_matrix(r_).as_quat(); f.write(f"{ti:.9f} {x[0]:.9f} {x[1]:.9f} {x[2]:.9f} {qq[0]:.9f} {qq[1]:.9f} {qq[2]:.9f} {qq[3]:.9f}\n")
    if (src / "frame_stats.csv").exists(): shutil.copy(src / "frame_stats.csv", out / "frame_stats.csv")
    meta.update(method=a.name, base=str(src), bridge=info); (out / "run_meta.json").write_text(json.dumps(meta, indent=1))
    print(a.seq, a.run, info, flush=True)

if __name__ == "__main__":
    main()
