#!/usr/bin/env python3
"""Two-view relative pose on REAL smoke (SubT-MRS SmokeRoom) with GT poses.

Pairs are drawn from the prepared fair-benchmark input (rectified, chassis cropped), split
by visibility class (clear / smoke / dense smoke) using the same labels as the SLAM
benchmark. Pose from essential matrix (RANSAC); error = max(rot err, transl.-direction err).
Matching failures count as 180 deg error (never dropped).
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.spatial.transform import Rotation as R

sys.path.insert(0, "/scratch/hanvitha/SLAM_Benchmark/fair_benchmark")
from common import SeqInput  # noqa: E402
from evaluate import visibility_classes  # noqa: E402
from model import ScatterPoint, load_superpoint_from_onnx  # noqa: E402
from lightglue import LightGlue  # noqa: E402
from lightglue.superpoint import SuperPoint  # noqa: E402

ONNX = "/scratch/hanvitha/SLAM_Benchmark/Rover-SLAM/onnxmodel/superpoint.onnx"
OUT = Path("/scratch/hanvitha/SLAM_Benchmark/scatterfeat/eval")


def make_pairs(seq, gaps=(6, 12), per=150, seed=0):
    gt = seq.gt()
    lab = seq.labels()
    cls = visibility_classes(lab, seq.meta["fps"])
    rng = np.random.default_rng(seed)
    pairs = []
    for g in gaps:
        for c in (0, 1, 2):
            cand = []
            for i in np.where(cls == c)[0]:
                j = i + g
                if j >= len(gt):
                    continue
                Ti, Tj = pose(gt[i]), pose(gt[j])
                T = np.linalg.inv(Tj) @ Ti
                if np.linalg.norm(T[:3, 3]) >= 0.15 or np.degrees(R.from_matrix(T[:3, :3]).magnitude()) > 4:
                    cand.append((i, j))
            sel = rng.choice(len(cand), min(per, len(cand)), replace=False) if cand else []
            pairs += [dict(i=int(cand[k][0]), j=int(cand[k][1]), gap=g, cls=c) for k in sel]
    return pairs


def pose(row):
    T = np.eye(4)
    T[:3, :3] = R.from_quat(row[4:8]).as_matrix()
    T[:3, 3] = row[1:4]
    return T


def angle(a, b):
    c = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)
    return np.degrees(np.arccos(np.clip(abs(c), -1, 1)))


def pose_error(p0, p1, K, T_gt):
    if len(p0) < 8:
        return 180.0, 0
    E, mask = cv2.findEssentialMat(p0, p1, K, cv2.RANSAC, 0.9999, 1.0)
    if E is None or E.shape != (3, 3):
        return 180.0, 0
    n, Rm, t, mask2 = cv2.recoverPose(E, p0, p1, K, mask=mask)
    er = np.degrees(R.from_matrix(T_gt[:3, :3].T @ Rm).magnitude())
    et = angle(t[:, 0], T_gt[:3, 3])
    return float(max(er, et)), int(mask.sum())


def epi_dist(p0, p1, K, T):
    """symmetric-free point-to-epipolar-line distance in image 1 under GT relative pose T (cam0->cam1)"""
    if len(p0) == 0:
        return np.zeros(0)
    t = T[:3, 3]
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    Ki = np.linalg.inv(K)
    Fm = Ki.T @ tx @ T[:3, :3] @ Ki
    h0 = np.c_[p0, np.ones(len(p0))]
    h1 = np.c_[p1, np.ones(len(p1))]
    l = (Fm @ h0.T).T
    return np.abs((h1 * l).sum(1)) / (np.linalg.norm(l[:, :2], axis=1) + 1e-12)


def auc(errors, ths=(5, 10, 20)):
    e = np.sort(np.asarray(errors))
    rec = (np.arange(len(e)) + 1) / len(e)
    e = np.r_[0.0, e]
    rec = np.r_[0.0, rec]
    out = {}
    for t in ths:
        k = np.searchsorted(e, t)
        x = np.r_[e[:k], t]
        y = np.r_[rec[:k], rec[k - 1]]
        out[f"auc@{t}"] = float(np.trapezoid(y, x) / t)
    return out


def dcp_dehaze(bgr):
    f = bgr.astype(np.float32) / 255
    dark = cv2.erode(f.min(2), np.ones((15, 15), np.uint8))
    k = max(1, int(dark.size * 0.001))
    idx = np.argpartition(dark.ravel(), -k)[-k:]
    A = f.reshape(-1, 3)[idx].mean(0)
    t = 1 - 0.95 * cv2.erode((f / A).min(2), np.ones((15, 15), np.uint8))
    t = cv2.GaussianBlur(t, (0, 0), 8).clip(0.1, 1)
    J = (f - A) / t[..., None] + A
    return (J.clip(0, 1) * 255).astype(np.uint8)


def scatter_invariant_norm(gray, sigma=16.0, k=3.0, eps=2.0 / 255):
    """Noise-aware local affine normalisation.
    Under I = g*J + o with g, o smooth at scale sigma, (I - mu)/s is invariant to (g, o).
    The denominator floor k*sigma_n (sensor noise, robust MAD estimate) prevents amplifying noise
    where scattering has removed the signal (s -> sigma_n)."""
    I = gray.astype(np.float32) / 255
    mu = cv2.GaussianBlur(I, (0, 0), sigma)
    var = cv2.GaussianBlur(I * I, (0, 0), sigma) - mu * mu
    s = np.sqrt(np.maximum(var, 0))
    hp = I - cv2.GaussianBlur(I, (0, 0), 1.0)
    sn = 1.4826 * np.median(np.abs(hp - np.median(hp)))
    z = (I - mu) / (s + k * sn + eps)
    return (np.clip(0.5 + 0.18 * z, 0, 1) * 255).astype(np.uint8)


class Learned:
    def __init__(self, kind, ckpt=None, dev="cuda", pre=None, maxkp=1024, rel_power=1.0):
        self.pre, self.dev, self.maxkp, self.rel_power = pre, dev, maxkp, rel_power
        if kind == "superpoint":
            self.net = load_superpoint_from_onnx(SuperPoint(max_num_keypoints=maxkp), ONNX).to(dev).eval()
            self.student = False
        else:
            args = json.loads((Path(ckpt).parent / "args.json").read_text())
            self.net = ScatterPoint(ONNX, use_stem=not args["no_stem"], use_film=not args["no_film"],
                                    use_rel=not args["no_rel"], stem_version=args.get("stem_version", 2), use_sin=args.get("sin", False)).to(dev).eval()
            self.net.load_state_dict(torch.load(ckpt, map_location=dev))
            self.student = True
        self.lg = LightGlue(features="superpoint").to(dev).eval()

    def feats(self, bgr):
        if self.pre == "clahe":
            g = cv2.createCLAHE(3.0, (8, 8)).apply(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        elif self.pre == "sin":
            g = scatter_invariant_norm(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        elif self.pre == "dcp":
            g = cv2.cvtColor(dcp_dehaze(bgr), cv2.COLOR_BGR2GRAY)
        else:
            g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        x = torch.from_numpy(g).float().div(255)[None, None].to(self.dev)
        with torch.no_grad():
            if self.student:
                kp, sc, de = self.net.extract(x, max_kp=self.maxkp, rel_power=self.rel_power)[0]
                return dict(keypoints=kp[None], descriptors=de[None], image_size=torch.tensor([[g.shape[1], g.shape[0]]], device=self.dev))
            o = self.net({"image": x})
            return dict(keypoints=o["keypoints"], descriptors=o["descriptors"], image_size=torch.tensor([[g.shape[1], g.shape[0]]], device=self.dev))

    def match(self, a, b):
        fa, fb = self.feats(a), self.feats(b)
        with torch.no_grad():
            m = self.lg({"image0": fa, "image1": fb})["matches"][0].cpu().numpy()
        return fa["keypoints"][0].cpu().numpy()[m[:, 0]], fb["keypoints"][0].cpu().numpy()[m[:, 1]]


class LGFeat:
    """Modern learned baselines with their own pretrained LightGlue (ALIKED, DISK)."""
    def __init__(self, kind, dev="cuda", maxkp=1024):
        from lightglue import ALIKED, DISK
        self.dev = dev
        self.ext = (ALIKED if kind == "aliked" else DISK)(max_num_keypoints=maxkp).to(dev).eval()
        self.lg = LightGlue(features=kind).to(dev).eval()

    def match(self, a, b):
        def f(bgr):
            x = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).float().div(255).permute(2, 0, 1)[None].to(self.dev)
            with torch.no_grad():
                return self.ext.extract(x)
        fa, fb = f(a), f(b)
        with torch.no_grad():
            m = self.lg({"image0": fa, "image1": fb})["matches"][0].cpu().numpy()
        return fa["keypoints"][0].cpu().numpy()[m[:, 0]], fb["keypoints"][0].cpu().numpy()[m[:, 1]]


class Classic:
    def __init__(self, kind):
        self.kind = kind
        self.det = cv2.ORB_create(2048) if kind == "orb" else cv2.SIFT_create(2048)
        self.norm = cv2.NORM_HAMMING if kind == "orb" else cv2.NORM_L2

    def match(self, a, b):
        ga, gb = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (a, b))
        ka, da = self.det.detectAndCompute(ga, None)
        kb, db = self.det.detectAndCompute(gb, None)
        if da is None or db is None or len(ka) < 2 or len(kb) < 2:
            return np.zeros((0, 2)), np.zeros((0, 2))
        mm = cv2.BFMatcher(self.norm).knnMatch(da, db, k=2)
        good = [m for m, n in (x for x in mm if len(x) == 2) if m.distance < 0.8 * n.distance]
        return (np.float32([ka[m.queryIdx].pt for m in good]).reshape(-1, 2),
                np.float32([kb[m.trainIdx].pt for m in good]).reshape(-1, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["orb", "sift", "superpoint", "superpoint+clahe", "superpoint+dcp"])
    ap.add_argument("--ckpt", action="append", default=[], help="name=path/to/last.pt")
    ap.add_argument("--seq", default="SmokeRoom_s1")
    ap.add_argument("--per", type=int, default=150)
    ap.add_argument("--tag", default="")
    ap.add_argument("--classes", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--student-pre", default=None)
    a = ap.parse_args()
    seq = SeqInput.load(a.seq)
    c = seq.calib
    K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])
    pairs = [p for p in make_pairs(seq, per=a.per) if p['cls'] in a.classes]
    gt = seq.gt()
    OUT.mkdir(parents=True, exist_ok=True)
    methods = {}
    for m in a.methods:
        if m in ("orb", "sift"):
            methods[m] = Classic(m)
        elif m in ("aliked", "disk"):
            methods[m] = LGFeat(m)
        elif m.startswith("superpoint"):
            methods[m] = Learned("superpoint", pre=m.split("+")[1] if "+" in m else None)
    for spec in a.ckpt:
        name, path = spec.split("=", 1)
        rp = 1.0
        if "@" in path:
            path, rp = path.split("@"); rp = float(rp)
        methods[name] = Learned("student", ckpt=path, rel_power=rp, pre=a.student_pre)
    cache = {}

    def img(i):
        if i not in cache:
            cache[i] = cv2.imread(seq.images[i])
        return cache[i]
    rows = []
    for name, m in methods.items():
        for p in pairs:
            T = np.linalg.inv(pose(gt[p["j"]])) @ pose(gt[p["i"]])
            p0, p1 = m.match(img(p["i"]), img(p["j"]))
            err, inl = pose_error(np.float64(p0), np.float64(p1), K, T)
            ed = epi_dist(np.float64(p0), np.float64(p1), K, T)
            rows.append(dict(method=name, **p, err=err, inliers=inl, matches=len(p0),
                             correct2=int((ed < 2).sum()), prec2=float((ed < 2).mean()) if len(ed) else 0.0))
        print(name, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"pairs_{a.seq}{a.tag}.csv", index=False)
    summ = []
    for (mname, cl), g in df.groupby(["method", "cls"]):
        summ.append(dict(method=mname, cls=["clear", "smoke", "dense"][cl], n=len(g), **auc(g.err.values),
                         inliers_med=float(g.inliers.median()), fail_rate=float((g.err >= 180).mean()),
                         precision2=float(g.correct2.sum() / max(g.matches.sum(), 1)), correct2_med=float(g.correct2.median())))
    S = pd.DataFrame(summ)
    S.to_csv(OUT / f"summary_{a.seq}{a.tag}.csv", index=False)
    pd.set_option("display.width", 200)
    print(S.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
