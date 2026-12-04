#!/usr/bin/env python3
"""Scene-prior consensus vs. standard consensus, two-view, REAL smoke, HELD-OUT fold (source < 7200).

Each correspondence i carries a learned prior pi_i = P(scene | observation) (ScatterPoint trust,
min over both endpoints). Estimators compared on identical matches:
  ransac      : OpenCV RANSAC essential matrix (count-based support; prior ignored)
  prior       : scene-prior consensus = hypotheses sampled proportionally to pi, model scored by
                sum_i pi_i * [inlier_i]  (MAP-style support under the scene/medium mixture),
                final refit on prior-weighted inliers.
Metrics per visibility class: pose AUC@10, failure rate, and the 'locked-on-medium' rate
(returned inliers mostly > 4 px from the GT epipolar line).
"""
import json
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, "/scratch/hanvitha/SLAM_Benchmark/fair_benchmark")
from common import SeqInput  # noqa: E402
from evaluate import visibility_classes  # noqa: E402
from eval_pairs import pose, epi_dist, auc, angle, make_pairs  # noqa: E402
from model import ScatterPoint  # noqa: E402
from lightglue import LightGlue  # noqa: E402
from lightglue.superpoint import SuperPoint  # noqa: E402
RUNS_DIR = __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "runs")  # FogFeat checkpoints: verify_repair/scatterfeat/runs/<name>/last.pt

ONNX = "/scratch/hanvitha/SLAM_Benchmark/Rover-SLAM/onnxmodel/superpoint.onnx"
ROOT = RUNS_DIR + "/"


def pose_err(Rm, t, T):
    return max(np.degrees(R.from_matrix(T[:3, :3].T @ Rm).magnitude()), angle(t.ravel(), T[:3, 3]))


def sampson(E, x0, x1):
    Ex0 = (E @ x0.T).T
    Etx1 = (E.T @ x1.T).T
    num = np.sum(x1 * Ex0, 1) ** 2
    return num / (Ex0[:, 0] ** 2 + Ex0[:, 1] ** 2 + Etx1[:, 0] ** 2 + Etx1[:, 1] ** 2 + 1e-12)


def prior_consensus(p0, p1, pi, K, iters=2000, th_px=1.0, rng=None):
    Ki = np.linalg.inv(K)
    x0 = (Ki @ np.c_[p0, np.ones(len(p0))].T).T
    x1 = (Ki @ np.c_[p1, np.ones(len(p1))].T).T
    th = (th_px / K[0, 0]) ** 2
    w = pi / pi.sum()
    best, bestE = -1, None
    for _ in range(iters):
        s = rng.choice(len(p0), 5, replace=False, p=w)
        Es, _ = cv2.findEssentialMat(p0[s], p1[s], K, method=cv2.LMEDS)
        if Es is None:
            continue
        for E in Es.reshape(-1, 3, 3):
            inl = sampson(E, x0, x1) < th
            score = pi[inl].sum()
            if score > best:
                best, bestE, bestinl = score, E, inl
    if bestE is None or bestinl.sum() < 5:
        return None, None, None
    n, Rm, t, _ = cv2.recoverPose(bestE, p0[bestinl], p1[bestinl], K)
    return Rm, t, bestinl


def main():
    dev = "cuda"
    rng = np.random.default_rng(0)
    runs = {"ScatterPoint(synthetic)": "scatterpoint_v5"}
    seq = SeqInput.load("SmokeRoom_s1")
    gt = seq.gt()
    src = seq.labels().source_index.values
    c = seq.calib
    K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])
    pairs = [p for p in make_pairs(seq, per=100) if src[p["j"]] < 7200]          # HELD-OUT fold only
    lg = LightGlue(features="superpoint").to(dev).eval()
    sp = SuperPoint(max_num_keypoints=1024).to(dev).eval()
    from model import load_superpoint_from_onnx
    load_superpoint_from_onnx(sp, ONNX)
    nets = {}
    for name, r in runs.items():
        a = json.load(open(ROOT + r + "/args.json"))
        n = ScatterPoint(ONNX, use_stem=False, use_film=False, use_rel=True, use_sin=a.get("sin", False)).to(dev).eval()
        n.load_state_dict(torch.load(ROOT + r + "/last.pt", map_location=dev))
        nets[name] = n

    def extract(net, img):
        g = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)).float().div(255)[None, None].to(dev)
        with torch.no_grad():
            if net is None:
                o = sp({"image": g})
                return o["keypoints"][0], o["descriptors"][0], None
            d = net.dense(g)
            kp, _, de = net.extract(g, max_kp=1024, rel_power=0)[0]
            H, W = g.shape[-2:]
            gr = (kp + 0.5) / torch.tensor([W, H], device=dev) * 2 - 1
            tr = F.grid_sample(d["rel"], gr[None, None], align_corners=False)[0, 0, 0]
            return kp, de, tr

    rows = []
    for p in pairs:
        A, B = cv2.imread(seq.images[p["i"]]), cv2.imread(seq.images[p["j"]])
        T = np.linalg.inv(pose(gt[p["j"]])) @ pose(gt[p["i"]])
        for name, net in [("SuperPoint", None)] + list(nets.items()):
            ka, da, ta = extract(net, A)
            kb, db, tb = extract(net, B)
            size = torch.tensor([[A.shape[1], A.shape[0]]], device=dev)
            with torch.no_grad():
                m = lg({"image0": dict(keypoints=ka[None], descriptors=da[None], image_size=size),
                        "image1": dict(keypoints=kb[None], descriptors=db[None], image_size=size)})["matches"][0]
            p0 = ka[m[:, 0]].cpu().numpy().astype(np.float64)
            p1 = kb[m[:, 1]].cpu().numpy().astype(np.float64)
            wrong = epi_dist(p0, p1, K, T) > 4
            ests = {"ransac": None}
            ests["uniform"] = np.ones(len(p0))                     # same estimator, no prior (control)
            if ta is not None:
                ests["prior"] = torch.minimum(ta[m[:, 0]], tb[m[:, 1]]).cpu().numpy().astype(np.float64)
            for est, pi in ests.items():
                err, locked = 180.0, np.nan
                if len(p0) >= 8 and (est != 'uniform' or len(p0) >= 8):
                    if est == "ransac":
                        E, mask = cv2.findEssentialMat(p0, p1, K, cv2.RANSAC, 0.9999, 1.0)
                        if E is not None and E.shape == (3, 3):
                            _, Rm, t, _ = cv2.recoverPose(E, p0, p1, K, mask=mask)
                            inl = mask.ravel().astype(bool)
                            err = pose_err(Rm, t, T)
                            locked = float(wrong[inl].mean() > 0.5) if inl.sum() else np.nan
                    else:
                        Rm, t, inl = prior_consensus(p0, p1, np.clip(pi, 1e-3, 1), K, rng=rng)
                        if Rm is not None:
                            err = pose_err(Rm, t, T)
                            locked = float(wrong[inl].mean() > 0.5)
                rows.append(dict(feat=name, est=est, cls=p["cls"], err=err, locked=locked))
    import pandas as pd
    df = pd.DataFrame(rows)
    out = []
    for (f, e, cl), g in df.groupby(["feat", "est", "cls"]):
        out.append(dict(features=f, estimator=e, cls=["clear", "haze", "dense"][cl], n=len(g), **auc(g.err.values),
                        fail=float((g.err >= 180).mean()), locked_on_medium=float(np.nanmean(g.locked))))
    S = pd.DataFrame(out)
    S.to_csv("/scratch/hanvitha/SLAM_Benchmark/scatterfeat/eval/consensus_heldout_control.csv", index=False)
    print(S.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
