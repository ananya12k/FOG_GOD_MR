#!/usr/bin/env python3
"""FogFeat-SP: privileged clear-view distillation of SuperPoint (same idea as train_feat.py for ALIKED).

Student SuperPoint (init = the Rover ONNX weights used by tri_matches.py) sees the FOGGY frame; the frozen teacher
(same weights) sees the pixel-aligned CLEAR frame. Losses:
  * detector: per-8x8-cell KL(teacher 65-way softmax || student 65-way softmax) (soft targets incl. dustbin),
    cells holding teacher keypoint mass weighted up;
  * descriptor: at teacher-clear and student keypoints, cosine to the teacher's clear descriptor + InfoNCE;
  * retention: with p_clear the student sees the clear image.
Native resolution (SuperPoint runs on the 640-px frames without resizing). Pretrained LightGlue(superpoint) unchanged.
Data as train_feat.py (LVS training worlds, pixel-aligned; SubT training frames + DHS synthetic scattering).
"""
import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path("/scratch/hanvitha/SLAM_Benchmark/scatterfeat")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, "/scratch/hanvitha/SLAM_Benchmark/fair_benchmark")
from fog import synth_scattering  # noqa: E402
from lightglue.superpoint import SuperPoint, sample_descriptors  # noqa: E402
from model import load_superpoint_from_onnx  # noqa: E402

ONNX = "/scratch/hanvitha/SLAM_Benchmark/Rover-SLAM/onnxmodel/superpoint.onnx"
W, H = 640, 360


class LVSFrames:
    LEVELS = ("light", "mid", "dense")

    def __init__(self, worlds):
        from common import SeqInput
        self.items = []
        for w in worlds:
            for L in ("Short", "Medium", "Long"):
                q = {lv: SeqInput.load(f"LVS_{w}{L}_{lv}") for lv in ("none",) + self.LEVELS}
                for k in range(len(q["none"].images)):
                    self.items.append({lv: q[lv].images[k] for lv in q})
        print("LVS frames:", len(self.items), "worlds", worlds, flush=True)

    def sample(self):
        it = random.choice(self.items)
        lv = random.choices(self.LEVELS, weights=(0.25, 0.35, 0.4))[0]
        rd = lambda p: cv2.resize(cv2.imread(p, cv2.IMREAD_GRAYSCALE), (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        return rd(it[lv]), rd(it["none"]), None


class SubTFrames:
    def __init__(self):
        self.files = sorted(p for p in (ROOT / "data/train_pool").glob("*.png") if not p.stem.endswith("_d"))
        print("SubT clear frames:", len(self.files), flush=True)

    def sample(self):
        p = random.choice(self.files)
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
        d = cv2.imread(str(p.with_name(p.stem + "_d.png")), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535
        s = max(H / g.shape[0], W / g.shape[1])
        if abs(s - 1) > 1e-3:
            g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        d = cv2.resize(d, (g.shape[1], g.shape[0]))
        y, x = random.randint(0, g.shape[0] - H), random.randint(0, g.shape[1] - W)
        return None, g[y:y + H, x:x + W], d[y:y + H, x:x + W]


def heads(sp, img):
    x = sp.relu(sp.conv1a(img)); x = sp.relu(sp.conv1b(x)); x = sp.pool(x)
    x = sp.relu(sp.conv2a(x)); x = sp.relu(sp.conv2b(x)); x = sp.pool(x)
    x = sp.relu(sp.conv3a(x)); x = sp.relu(sp.conv3b(x)); x = sp.pool(x)
    x = sp.relu(sp.conv4a(x)); x = sp.relu(sp.conv4b(x))
    logits = sp.convPb(sp.relu(sp.convPa(x)))
    d = F.normalize(sp.convDb(sp.relu(sp.convDa(x))), p=2, dim=1)
    return logits, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--lvs-worlds", default="Cabin,Forest")
    ap.add_argument("--p-subt", type=float, default=0.4)
    ap.add_argument("--p-clear", type=float, default=0.15)
    ap.add_argument("--minutes", type=float, default=75)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--kp", type=int, default=1024)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda"
    out = ROOT / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(a), open(out / "args.json", "w"), indent=1)
    teacher = load_superpoint_from_onnx(SuperPoint(max_num_keypoints=a.kp), ONNX).to(dev).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = copy.deepcopy(teacher).train()
    for p in student.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(student.parameters(), lr=a.lr, weight_decay=1e-5)
    lvs = LVSFrames([w for w in a.lvs_worlds.split(",") if w]) if a.lvs_worlds else None
    subt = SubTFrames() if a.p_subt > 0 else None
    t0, step, log = time.time(), 0, open(out / "train_log.txt", "a")
    total, last_ck = a.minutes * 60, time.time()
    acc = dict(lk=0.0, ld=0.0, rep=0.0, cos=0.0, top1=0.0, n=0)
    while time.time() - t0 < total:
        frac = (time.time() - t0) / total
        lr = a.lr * min(1.0, (step + 1) / 200) * (0.5 * (1 + math.cos(math.pi * frac)) * 0.98 + 0.02)
        for gp in opt.param_groups:
            gp["lr"] = lr
        opt.zero_grad(set_to_none=True)
        for _ in range(a.bs):
            use_subt = subt is not None and (lvs is None or random.random() < a.p_subt)
            fog, clear, depth = (subt if use_subt else lvs).sample()
            if random.random() < 0.5:
                fog = None if fog is None else fog[:, ::-1].copy(); clear = clear[:, ::-1].copy()
                depth = None if depth is None else depth[:, ::-1].copy()
            J = torch.from_numpy(clear)[None, None].to(dev)
            if fog is None:
                with torch.no_grad():
                    I = synth_scattering(J, torch.from_numpy(depth)[None, None].to(dev), p_clear=0.0)[0]
            else:
                I = torch.from_numpy(fog)[None, None].to(dev)
            if random.random() < a.p_clear:
                I = J
            I = (I.clamp(0, 1) ** random.uniform(0.8, 1.25) * random.uniform(0.8, 1.2) + torch.randn_like(I) * random.uniform(0, 0.01)).clamp(0, 1)
            with torch.no_grad():
                lT, dT_map = heads(teacher, J)
                kT = teacher({"image": J})["keypoints"][0]
                kS = student({"image": I})["keypoints"][0]
            lS, dS_map = heads(student, I)
            pT = lT.softmax(1)
            kl = (pT * (pT.clamp_min(1e-8).log() - lS.log_softmax(1))).sum(1)        # (1,h,w)
            wcell = 1.0 + 4.0 * (1 - pT[:, -1])
            lk = (wcell * kl).sum() / wcell.sum()
            kp = torch.cat([kT, kS[: a.kp // 2]], 0)
            if len(kp) < 8:
                continue
            dS = sample_descriptors((kp - student.coords_offset)[None], dS_map, 8)[0].T
            with torch.no_grad():
                dT = sample_descriptors((kp - teacher.coords_offset)[None], dT_map, 8)[0].T
            cos = (dS * dT).sum(1)
            logits = dS @ dT.T / a.tau
            tgt = torch.arange(len(kp), device=dev)
            ld = (1 - cos).mean() + 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt))
            ((lk + ld) / a.bs).backward()
            with torch.no_grad():
                rep = float((torch.cdist(kT, kS).min(1).values < 3).float().mean()) if len(kS) and len(kT) else 0.0
            acc["lk"] += float(lk); acc["ld"] += float(ld); acc["rep"] += rep; acc["cos"] += float(cos.mean())
            acc["top1"] += float((logits.argmax(1) == tgt).float().mean()); acc["n"] += 1
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 50 == 0:
            n = max(acc["n"], 1)
            msg = (f"step {step} t={(time.time()-t0)/60:.1f}m lr={lr:.2e} kl={acc['lk']/n:.4f} rep={acc['rep']/n:.3f} "
                   f"desc={acc['ld']/n:.3f} cos={acc['cos']/n:.3f} top1={acc['top1']/n:.3f}")
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
            acc = dict(lk=0.0, ld=0.0, rep=0.0, cos=0.0, top1=0.0, n=0)
        if time.time() - last_ck > 900:
            torch.save(student.state_dict(), out / "last.pt"); last_ck = time.time()
    torch.save(student.state_dict(), out / "last.pt")
    print("done", step, flush=True)


if __name__ == "__main__":
    main()
