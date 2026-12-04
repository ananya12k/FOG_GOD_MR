#!/usr/bin/env python3
"""DefogNet: a learned, physics-structured inverse of scattering, used as OUR method's front-end (baselines always
see the raw frames).

Scattering model: I = J*t + A*(1 - t). The network predicts a transmission map t(x) in [t_min, 1] and a global
airlight A (3 channels) from the foggy frame I, inverts the model J0 = (I - A(1 - t)) / t, and adds a small learned
residual (for what the model does not capture: glow, noise, non-uniform airlight). Training pairs are pixel-aligned
(fog, clear): LVS renders of the training worlds (leave-one-world-out) and, for the SubT model, clear SubT training
frames with synthetic colour fog. With probability p_clear the input is the clear frame and the target is itself,
so the module is (near) identity on clear input.
Loss: L1(J, clear) + L1 of image gradients + small total-variation prior on t.
Usage: train_defog.py --name dfg_noTemple --lvs-worlds Cabin,Forest --minutes 45
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path("/scratch/hanvitha/SLAM_Benchmark/scatterfeat")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, "/scratch/hanvitha/SLAM_Benchmark/fair_benchmark")
from fog import lowfreq_noise  # noqa: E402

T_MIN = 0.08


def cbr(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU(),
                         nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU())


class DefogNet(nn.Module):
    def __init__(self, c=(32, 64, 128, 192)):
        super().__init__()
        self.e1, self.e2, self.e3, self.e4 = cbr(3, c[0]), cbr(c[0], c[1]), cbr(c[1], c[2]), cbr(c[2], c[3])
        self.d3, self.d2, self.d1 = cbr(c[3] + c[2], c[2]), cbr(c[2] + c[1], c[1]), cbr(c[1] + c[0], c[0])
        self.head_t = nn.Conv2d(c[0], 1, 3, padding=1)
        self.head_r = nn.Conv2d(c[0], 3, 3, padding=1)
        self.head_a = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c[3], 64), nn.SiLU(), nn.Linear(64, 3))
        nn.init.zeros_(self.head_r.weight); nn.init.zeros_(self.head_r.bias)
        nn.init.constant_(self.head_t.bias, 3.0)          # start near t = 1 (identity)

    def forward(self, I):
        h, w = I.shape[-2:]
        ph, pw = (-h) % 8, (-w) % 8
        x = F.pad(I, (0, pw, 0, ph), mode="replicate")
        e1 = self.e1(x); e2 = self.e2(F.avg_pool2d(e1, 2)); e3 = self.e3(F.avg_pool2d(e2, 2)); e4 = self.e4(F.avg_pool2d(e3, 2))
        up = lambda a, b: F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.d3(torch.cat([up(e4, e3), e3], 1)); d2 = self.d2(torch.cat([up(d3, e2), e2], 1)); d1 = self.d1(torch.cat([up(d2, e1), e1], 1))
        t = T_MIN + (1 - T_MIN) * torch.sigmoid(self.head_t(d1))[..., :h, :w]
        A = torch.sigmoid(self.head_a(e4))[:, :, None, None]
        J0 = (I - A * (1 - t)) / t
        J = J0 + 0.2 * torch.tanh(self.head_r(d1))[..., :h, :w]
        return J.clamp(0, 1), t, A


class LVSPairs:
    LEVELS = ("light", "mid", "dense")

    def __init__(self, worlds):
        from common import SeqInput
        self.items = []
        for w in worlds:
            for L in ("Short", "Medium", "Long"):
                q = {lv: SeqInput.load(f"LVS_{w}{L}_{lv}") for lv in ("none",) + self.LEVELS}
                for k in range(len(q["none"].images)):
                    self.items.append({lv: q[lv].images[k] for lv in q})
        self.cache = {}
        print("LVS frames:", len(self.items), worlds, flush=True)

    def rd(self, p):
        if p not in self.cache:
            if len(self.cache) > 6000:
                self.cache.clear()
            self.cache[p] = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        return self.cache[p]

    def sample(self):
        it = random.choice(self.items)
        lv = random.choices(self.LEVELS, weights=(0.25, 0.35, 0.4))[0]
        return self.rd(it[lv]), self.rd(it["none"])


class SubTFog:
    """Clear SubT training frames (colour) + synthetic colour scattering with depth (Depth-Anything relative depth)."""

    def __init__(self):
        self.files = sorted(p for p in (ROOT / "data/train_pool").glob("*.png") if not p.stem.endswith("_d"))

    def sample(self):
        p = random.choice(self.files)
        J = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        d = cv2.imread(str(p.with_name(p.stem + "_d.png")), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535
        h, w = d.shape
        beta = math.exp(random.uniform(math.log(0.5), math.log(5.0)))
        het = random.uniform(0, 0.6)
        nz = lowfreq_noise(1, h, w, "cpu")[0, 0].numpy()
        t = np.exp(-beta * np.exp(het * nz - 0.5 * het ** 2) * (random.uniform(0, 0.3) + random.uniform(0.5, 1.5) * d))
        A = np.clip(random.uniform(0.5, 1.0) + np.random.uniform(-0.05, 0.05, 3), 0, 1)
        I = J * t[..., None] + A * (1 - t[..., None])
        I = np.clip(I + np.random.normal(0, random.uniform(0.002, 0.01), I.shape), 0, 1)
        return (I * 255).astype(np.uint8), (J * 255).astype(np.uint8)


def crop_pair(a, b, s=256):
    h, w = a.shape[:2]
    y, x = random.randint(0, h - s), random.randint(0, w - s)
    a, b = a[y:y + s, x:x + s], b[y:y + s, x:x + s]
    if random.random() < 0.5:
        a, b = a[:, ::-1], b[:, ::-1]
    return a, b


def grad_l1(x, y):
    gx = lambda z: z[..., :, 1:] - z[..., :, :-1]
    gy = lambda z: z[..., 1:, :] - z[..., :-1, :]
    return (gx(x) - gx(y)).abs().mean() + (gy(x) - gy(y)).abs().mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--lvs-worlds", default="Cabin,Forest")
    ap.add_argument("--p-subt", type=float, default=0.0)
    ap.add_argument("--p-clear", type=float, default=0.15)
    ap.add_argument("--minutes", type=float, default=45)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda"
    out = ROOT / "runs" / a.name; out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(a), open(out / "args.json", "w"), indent=1)
    net = DefogNet().to(dev).train()
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    lvs = LVSPairs([w for w in a.lvs_worlds.split(",") if w])
    subt = SubTFog() if a.p_subt > 0 else None
    t0, step, log = time.time(), 0, open(out / "train_log.txt", "a")
    total, last_ck = a.minutes * 60, time.time()
    acc = dict(l1=0.0, l1_in=0.0, n=0)
    while time.time() - t0 < total:
        frac = (time.time() - t0) / total
        lr = a.lr * min(1.0, (step + 1) / 200) * (0.5 * (1 + math.cos(math.pi * frac)) * 0.98 + 0.02)
        for gp in opt.param_groups:
            gp["lr"] = lr
        xs, ys = [], []
        for _ in range(a.bs):
            I, J = (subt if (subt is not None and random.random() < a.p_subt) else lvs).sample()
            if random.random() < a.p_clear:
                I = J
            I, J = crop_pair(I, J)
            xs.append(np.ascontiguousarray(I)); ys.append(np.ascontiguousarray(J))
        X = torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).float().div(255).to(dev)
        Y = torch.from_numpy(np.stack(ys)).permute(0, 3, 1, 2).float().div(255).to(dev)
        Jp, t, A = net(X)
        tv = (t[..., :, 1:] - t[..., :, :-1]).abs().mean() + (t[..., 1:, :] - t[..., :-1, :]).abs().mean()
        l1 = (Jp - Y).abs().mean()
        loss = l1 + 1.0 * grad_l1(Jp, Y) + 0.01 * tv
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        step += 1
        acc["l1"] += float(l1); acc["l1_in"] += float((X - Y).abs().mean()); acc["n"] += 1
        if step % 100 == 0:
            n = acc["n"]
            msg = f"step {step} t={(time.time()-t0)/60:.1f}m lr={lr:.2e} L1 {acc['l1']/n:.4f} (input L1 {acc['l1_in']/n:.4f})"
            print(msg, flush=True); log.write(msg + "\n"); log.flush(); acc = dict(l1=0.0, l1_in=0.0, n=0)
        if time.time() - last_ck > 600:
            torch.save(net.state_dict(), out / "last.pt"); last_ck = time.time()
    torch.save(net.state_dict(), out / "last.pt")
    print("done", step, flush=True)


if __name__ == "__main__":
    main()
