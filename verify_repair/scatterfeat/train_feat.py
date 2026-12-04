#!/usr/bin/env python3
"""FogFeat: privileged clear-view distillation of a keypoint detector + descriptor (ALIKED) for fog.

Idea. Scattering (fog / smoke) is a per-pixel loss of contrast plus airlight, but the scene geometry and hence the
ideal keypoints and descriptors are those of the clear image at the same pixels. With pixel-aligned (fog, clear)
pairs we train a student copy of ALIKED that sees the FOGGY image to reproduce what the frozen pretrained ALIKED
computes on the CLEAR image:
  * detector: (i) per 8x8 cell softmax cross-entropy towards the teacher's clear keypoint location (cells that
    contain a teacher keypoint), (ii) peak-weighted L2 to the teacher's clear score map;
  * descriptor: at the union of teacher-clear and student keypoints, the student's (fog) descriptor must match
    the teacher's (clear) descriptor of the same point: cosine term + an InfoNCE term over all keypoints of the
    image, so the student stays discriminative;
  * retention: with probability p_clear the student sees the clear image too (no regression on clear input).
Because the student imitates the teacher's descriptor space, the PRETRAINED LightGlue(ALIKED) matcher is used
unchanged at test time (drop-in replacement of the extractor).

Pixel-aligned data (no test data):
  * LVS rendered fog (light/mid/dense) of the TRAINING worlds only (leave-one-world-out: --lvs-worlds);
  * clear SubT-MRS training frames (data/train_pool; SmokeRoom never used) with DHS synthetic scattering.
Usage: train_feat.py --name fogfeat_noTemple --lvs-worlds Cabin,Forest --minutes 150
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
from fog_vol import synth_volumetric  # noqa: E402
from lightglue import ALIKED  # noqa: E402

W, H = 1024, 576          # inference resolution (ALIKED resizes the 640-px frames to 1024 on the long side)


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
        rd = lambda p: cv2.resize(cv2.imread(p, cv2.IMREAD_GRAYSCALE), (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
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
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
        d = cv2.resize(d, (g.shape[1], g.shape[0]))
        y, x = random.randint(0, g.shape[0] - H), random.randint(0, g.shape[1] - W)
        return None, g[y:y + H, x:x + W], d[y:y + H, x:x + W]


def freeze_bn(m):
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--lvs-worlds", default="Cabin,Forest")
    ap.add_argument("--p-subt", type=float, default=0.4)
    ap.add_argument("--p-clear", type=float, default=0.15, help="retention: student sees the clear image")
    ap.add_argument("--minutes", type=float, default=150)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--kp", type=int, default=1024)
    ap.add_argument("--w-score", type=float, default=1.0)
    ap.add_argument("--w-desc", type=float, default=1.0)
    ap.add_argument("--w-kp", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fog", default="dhs", choices=["dhs", "vhs"], help="synthetic scattering model for SubT-MRS frames")
    ap.add_argument("--init", default="", help="continue from a student checkpoint (runs/<init>/last.pt)")
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda"
    out = ROOT / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(a), open(out / "args.json", "w"), indent=1)
    teacher = ALIKED(max_num_keypoints=a.kp, detection_threshold=0.0).to(dev).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = copy.deepcopy(teacher)
    if a.init:
        student.load_state_dict(torch.load(ROOT / "runs" / a.init / "last.pt", map_location=dev))
    for p in student.parameters():
        p.requires_grad_(True)
    student.train(); freeze_bn(student)
    opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=a.lr, weight_decay=1e-5)
    lvs = LVSFrames([w for w in a.lvs_worlds.split(",") if w]) if a.lvs_worlds else None
    subt = SubTFrames() if a.p_subt > 0 else None
    t0, step, log = time.time(), 0, open(out / "train_log.txt", "a")
    total, last_ck = a.minutes * 60, time.time()
    acc = dict(ls=0.0, ld=0.0, lk=0.0, rep=0.0, cos=0.0, top1=0.0, n=0)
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
                    Dt = torch.from_numpy(depth)[None, None].to(dev)
                    I = synth_volumetric(J, Dt)[0] if a.fog == "vhs" else synth_scattering(J, Dt, p_clear=0.0)[0]
            else:
                I = torch.from_numpy(fog)[None, None].to(dev)
            if random.random() < a.p_clear:
                I = J
            # photometric jitter on the student input only (gain/gamma/noise)
            I = (I.clamp(0, 1) ** random.uniform(0.8, 1.25) * random.uniform(0.8, 1.2) + torch.randn_like(I) * random.uniform(0, 0.01)).clamp(0, 1)
            with torch.no_grad():
                fmT, smT = teacher.extract_dense_map(J.repeat(1, 3, 1, 1))
                kT, _, _ = teacher.dkd(smT)
            fmS, smS = student.extract_dense_map(I.repeat(1, 3, 1, 1))
            with torch.no_grad():
                kS, _, _ = student.dkd(smS.detach())
            kp = torch.cat([kT[0], kS[0][: a.kp // 2]], 0)
            # detector: peak-weighted L2 to the teacher's clear score map
            wmap = 1.0 + 20.0 * smT
            ls = (wmap * (smS - smT) ** 2).mean() / wmap.mean()
            # keypoint location: per-cell softmax CE towards the teacher's clear keypoint
            h, w = smS.shape[-2:]
            px = ((kT[0] + 1) / 2 * torch.tensor([w - 1, h - 1], device=dev)).round().long()
            px[:, 0].clamp_(0, w - 1); px[:, 1].clamp_(0, h - 1)
            cid = (px[:, 1] // 8) * (w // 8) + px[:, 0] // 8
            pin = (px[:, 1] % 8) * 8 + px[:, 0] % 8
            lg = torch.logit(smS[0, 0, : h // 8 * 8, : w // 8 * 8].clamp(1e-4, 1 - 1e-4))
            cells = lg.reshape(h // 8, 8, w // 8, 8).permute(0, 2, 1, 3).reshape(-1, 64)
            ok = (px[:, 1] < h // 8 * 8) & (px[:, 0] < w // 8 * 8)
            lk = F.cross_entropy(cells[cid[ok]], pin[ok])
            with torch.no_grad():
                pS = (kS[0] + 1) / 2 * torch.tensor([w - 1, h - 1], device=dev)
                pT = (kT[0] + 1) / 2 * torch.tensor([w - 1, h - 1], device=dev)
                rep = float((torch.cdist(pT, pS).min(1).values < 3).float().mean())
            dS = student.desc_head(fmS, [kp])[0][0]
            with torch.no_grad():
                dT = teacher.desc_head(fmT, [kp])[0][0]
            cos = (dS * dT).sum(1)
            logits = dS @ dT.T / a.tau
            tgt = torch.arange(len(kp), device=dev)
            ld = (1 - cos).mean() + 0.5 * (F.cross_entropy(logits, tgt) + F.cross_entropy(logits.T, tgt))
            loss = (a.w_score * 100 * ls + a.w_kp * lk + a.w_desc * ld) / a.bs
            loss.backward()
            acc["ls"] += float(ls); acc["ld"] += float(ld); acc["lk"] += float(lk); acc["rep"] += rep; acc["cos"] += float(cos.mean())
            acc["top1"] += float((logits.argmax(1) == tgt).float().mean()); acc["n"] += 1
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 50 == 0:
            n = max(acc["n"], 1)
            msg = (f"step {step} t={(time.time()-t0)/60:.1f}m lr={lr:.2e} score={acc['ls']/n*100:.4f} kp={acc['lk']/n:.3f} rep={acc['rep']/n:.3f} desc={acc['ld']/n:.3f} "
                   f"cos={acc['cos']/n:.3f} top1={acc['top1']/n:.3f}")
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
            acc = dict(ls=0.0, ld=0.0, lk=0.0, rep=0.0, cos=0.0, top1=0.0, n=0)
        if time.time() - last_ck > 900:
            torch.save(student.state_dict(), out / "last.pt"); last_ck = time.time()
    torch.save(student.state_dict(), out / "last.pt")
    print("done", step, flush=True)


if __name__ == "__main__":
    main()
