#!/usr/bin/env python3
"""DIAGNOSIS ONLY (uses GT to label steps): on dense-fog LVS sequences, which matchers give an accurate
two-view model on the steps where DROID fails? For each GT-bad DROID step k (rotation > 2 deg or
direction > 20 deg off), and each matcher, match frames (k, k+1), E-RANSAC + cheirality, and record
whether the verified model is accurate (rotation < 2 deg and direction < 20 deg vs GT).
Usage: diag_matchers.py out.csv seq1 seq2 ...
"""
import sys

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, "/scratch/hanvitha/SLAM_Benchmark/scatterfeat")
from common import RESULTS, SeqInput, read_tum  # noqa: E402
from lightglue import ALIKED, DISK, LightGlue  # noqa: E402
from lightglue.superpoint import SuperPoint  # noqa: E402
from model import load_superpoint_from_onnx  # noqa: E402
from tri_matches import sin_norm  # noqa: E402
from verified_scale import rel_pose  # noqa: E402

dev = "cuda"
EXTR = {
    "sp": (lambda: load_superpoint_from_onnx(SuperPoint(max_num_keypoints=1024),
                                             "/scratch/hanvitha/SLAM_Benchmark/Rover-SLAM/onnxmodel/superpoint.onnx"), "superpoint"),
    "aliked": (lambda: ALIKED(max_num_keypoints=2048, detection_threshold=0.0), "aliked"),
    "disk": (lambda: DISK(max_num_keypoints=2048), "disk"),
}


def load(name):
    f, feat = EXTR[name]
    return f().to(dev).eval(), LightGlue(features=feat).to(dev).eval()


@torch.no_grad()
def match(ex, lg, imA, imB, gray):
    def prep(im):
        if gray:
            return torch.from_numpy(im).float().div(255)[None, None].to(dev)
        return torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_GRAY2RGB)).permute(2, 0, 1).float().div(255)[None].to(dev)
    fa = ex.extract(prep(imA)) if hasattr(ex, "extract") and not gray else ex({"image": prep(imA)})
    fb = ex.extract(prep(imB)) if hasattr(ex, "extract") and not gray else ex({"image": prep(imB)})
    for f, im in ((fa, imA), (fb, imB)):
        f["image_size"] = torch.tensor([[im.shape[1], im.shape[0]]], device=dev)
    m = lg({"image0": fa, "image1": fb})["matches"][0].cpu().numpy()
    return fa["keypoints"][0].cpu().numpy()[m[:, 0]].astype(np.float64), fb["keypoints"][0].cpu().numpy()[m[:, 1]].astype(np.float64)


def main(out, seqs):
    models = {n: load(n) for n in EXTR}
    rows = []
    for s in seqs:
        q = SeqInput.load(s); g = q.gt(); G = g[:, 1:4]; Rg = R.from_quat(g[:, 4:8]).as_matrix()
        c = q.calib; K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])
        t, X, Q = read_tum(RESULTS / s / "droid/run_01/trajectory_final.txt"); Rw = R.from_quat(Q).as_matrix()
        for k in range(len(X) - 1):
            Rt = Rg[k + 1].T @ Rg[k]; tg = Rg[k + 1].T @ (G[k] - G[k + 1])
            if np.linalg.norm(tg) < 1e-6:
                continue
            tg /= np.linalg.norm(tg)
            Rd = Rw[k + 1].T @ Rw[k]; td = Rw[k + 1].T @ (X[k] - X[k + 1])
            rd = np.degrees(R.from_matrix(Rt.T @ Rd).magnitude()); dd = np.degrees(np.arccos(np.clip(td @ tg / (np.linalg.norm(td) + 1e-12), -1, 1)))
            if not (rd > 2 or dd > 20):
                continue
            A = cv2.imread(q.images[k], cv2.IMREAD_GRAYSCALE); B = cv2.imread(q.images[k + 1], cv2.IMREAD_GRAYSCALE)
            row = dict(seq=s, k=k)
            for n, (ex, lg) in models.items():
                for pre in ("raw", "sin"):
                    a, b = (A, B) if pre == "raw" else (sin_norm(A), sin_norm(B))
                    p0, p1 = match(ex, lg, a, b, gray=(n == "sp"))
                    ok = False; inl = 0
                    if len(p0) >= 12:
                        r = rel_pose(p0, p1, K)
                        if r is not None:
                            inl = int(r[2].sum())
                            re = np.degrees(R.from_matrix(Rt.T @ r[0]).magnitude())
                            de = np.degrees(np.arccos(np.clip(r[1] @ tg / np.linalg.norm(r[1]), -1, 1)))
                            ok = bool(re < 2 and de < 20)
                    row[f"{n}_{pre}_ok"] = ok; row[f"{n}_{pre}_inl"] = inl
            rows.append(row)
        print(s, "bad steps", sum(1 for r in rows if r["seq"] == s), flush=True)
    D = pd.DataFrame(rows); D.to_csv(out, index=False)
    oks = [c for c in D if c.endswith("_ok")]
    print(D[oks].mean().round(3).to_string())
    print("union all:", D[oks].any(axis=1).mean().round(3), " sp_raw:", D.sp_raw_ok.mean().round(3))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
