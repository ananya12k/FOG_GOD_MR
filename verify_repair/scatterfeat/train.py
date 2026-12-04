#!/usr/bin/env python3
"""Train ScatterPoint (or an ablation) with visibility-weighted cross-fog distillation."""
import argparse
import json
import random
import time
from pathlib import Path

import cv2
import kornia.geometry as KG
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from fog import synth_scattering
from model import ScatterPoint, load_superpoint_from_onnx
from lightglue.superpoint import SuperPoint, simple_nms

ROOT = Path("/scratch/hanvitha/SLAM_Benchmark/scatterfeat")
ONNX = "/scratch/hanvitha/SLAM_Benchmark/Rover-SLAM/onnxmodel/superpoint.onnx"


class Pool(Dataset):
    def __init__(self, d, size=(240, 320), n=200000):
        self.files = sorted(p for p in Path(d).glob("*.png") if not p.stem.endswith("_d"))
        self.size, self.n = size, n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        p = random.choice(self.files)
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
        dp = cv2.imread(str(p.with_name(p.stem + "_d.png")), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535
        h, w = self.size
        s = random.uniform(max(h / im.shape[0], w / im.shape[1]) * 1.05, max(1.0, max(h / im.shape[0], w / im.shape[1]) * 1.6))
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        dp = cv2.resize(dp, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_LINEAR)
        y = random.randint(0, im.shape[0] - h)
        x = random.randint(0, im.shape[1] - w)
        im, dp = im[y:y + h, x:x + w], dp[y:y + h, x:x + w]
        if random.random() < 0.5:
            im, dp = im[:, ::-1].copy(), dp[:, ::-1].copy()
        g = random.uniform(0.7, 1.4)  # photometric jitter of the clear radiance
        im = np.clip(im ** g * random.uniform(0.7, 1.15), 0, 1)
        return torch.from_numpy(im)[None], torch.from_numpy(dp)[None]


def random_homography(b, h, w, dev):
    pts = torch.tensor([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=torch.float32, device=dev)[None].repeat(b, 1, 1)
    c = pts.mean(1, keepdim=True)
    ang = torch.empty(b, device=dev).uniform_(-0.3, 0.3)
    sc = torch.empty(b, 1, 1, device=dev).uniform_(0.8, 1.25)
    R = torch.stack([torch.stack([ang.cos(), -ang.sin()], -1), torch.stack([ang.sin(), ang.cos()], -1)], 1)
    q = torch.einsum("bij,bnj->bni", R, (pts - c) * sc) + c
    q = q + torch.empty(b, 4, 2, device=dev).uniform_(-1, 1) * torch.tensor([w, h], device=dev) * 0.08
    q = q + torch.empty(b, 1, 2, device=dev).uniform_(-1, 1) * torch.tensor([w, h], device=dev) * 0.08
    return KG.get_perspective_transform(pts.contiguous(), q.contiguous())


def teacher_keypoints(logits, k, valid):
    s = torch.softmax(logits, 1)[:, :-1]
    b, _, h, w = s.shape
    s = s.permute(0, 2, 3, 1).reshape(b, h, w, 8, 8).permute(0, 1, 3, 2, 4).reshape(b, h * 8, w * 8)
    s = simple_nms(s, 4) * valid
    s[:, :8] = 0; s[:, -8:] = 0; s[:, :, :8] = 0; s[:, :, -8:] = 0
    v, idx = s.flatten(1).topk(k, dim=1)
    xy = torch.stack([idx % (w * 8), idx // (w * 8)], -1).float()
    return xy, v


def sample(mapp, xy):
    """bilinear sample (B,C,h,w) cell map at pixel coords xy (B,K,2) -> (B,K,C)"""
    H, W = mapp.shape[-2] * 8, mapp.shape[-1] * 8
    g = (xy + 0.5) / torch.tensor([W, H], device=xy.device) * 2 - 1
    return F.grid_sample(mapp, g[:, None], mode="bilinear", align_corners=False)[:, :, 0].transpose(1, 2)


def sample_px(mapp, xy):
    H, W = mapp.shape[-2:]
    g = (xy + 0.5) / torch.tensor([W, H], device=xy.device) * 2 - 1
    return F.grid_sample(mapp, g[:, None], mode="bilinear", align_corners=False)[:, :, 0].transpose(1, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--no-stem", action="store_true")
    ap.add_argument("--no-film", action="store_true")
    ap.add_argument("--no-rel", action="store_true")
    ap.add_argument("--no-visw", action="store_true", help="disable visibility weighting")
    ap.add_argument("--minutes", type=float, default=100)
    ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--kp", type=int, default=256)
    ap.add_argument("--lam-match", type=float, default=1.0)
    ap.add_argument("--stem-version", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sin", action="store_true", help="scattering-invariant normalisation input layer")
    ap.add_argument("--rel-target", default="match", choices=["match", "scene"],
                    help="scene: reliability supervised on the student's own fogged detections "
                         "(positive = coincides with a clear-image teacher keypoint at visible depth)")
    ap.add_argument("--init-from", help="checkpoint whose SuperPoint weights initialise the student (residual physics)")
    a = ap.parse_args()
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    dev = "cuda"
    out = ROOT / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=2))

    teacher = load_superpoint_from_onnx(SuperPoint(), ONNX).to(dev).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = ScatterPoint(ONNX, use_stem=not a.no_stem, use_film=not a.no_film, use_rel=not a.no_rel,
                           stem_version=a.stem_version, use_sin=a.sin).to(dev).train()
    if a.init_from:
        src = torch.load(a.init_from, map_location=dev)
        own = student.state_dict()
        for k, v in src.items():
            if k not in own:
                continue
            if k == "sp.conv1a.weight" and own[k].shape != v.shape:   # 1-ch -> [I, J, t] input
                own[k].zero_(); own[k][:, :v.shape[1]] = v
            elif own[k].shape == v.shape:
                own[k].copy_(v)
        student.load_state_dict(own)
        print("initialised from", a.init_from)
    new = [p for n, p in student.named_parameters() if not n.startswith("sp.") or n.startswith("sp.conv1a")]
    old = [p for n, p in student.named_parameters() if n.startswith("sp.") and not n.startswith("sp.conv1a")]
    opt = torch.optim.AdamW([{"params": old, "lr": 1e-4}, {"params": new, "lr": 5e-4}], weight_decay=1e-5)
    scaler = torch.cuda.amp.GradScaler()
    dl = DataLoader(Pool(ROOT / "data/train_pool"), batch_size=a.bs, num_workers=8, drop_last=True, persistent_workers=True)

    def tdense(x):
        sp = teacher
        y = sp.relu(sp.conv1a(x)); y = sp.relu(sp.conv1b(y)); y = sp.pool(y)
        y = sp.relu(sp.conv2a(y)); y = sp.relu(sp.conv2b(y)); y = sp.pool(y)
        y = sp.relu(sp.conv3a(y)); y = sp.relu(sp.conv3b(y)); y = sp.pool(y)
        y = sp.relu(sp.conv4a(y)); y = sp.relu(sp.conv4b(y))
        return sp.convPb(sp.relu(sp.convPa(y))), F.normalize(sp.convDb(sp.relu(sp.convDa(y))), dim=1)

    t0 = time.time()
    it = 0
    log = (out / "log.jsonl").open("a")
    total_s = a.minutes * 60
    for J, D in dl:
        J, D = J.to(dev, non_blocking=True), D.to(dev, non_blocking=True)
        b, _, h, w = J.shape
        Hm = random_homography(b, h, w, dev)
        Jb = KG.warp_perspective(J, Hm, (h, w), padding_mode="zeros")
        Db = KG.warp_perspective(D, Hm, (h, w))
        Vb = KG.warp_perspective(torch.ones_like(J), Hm, (h, w)) > 0.99
        with torch.no_grad():
            Ia, ta, Aa, ga, oa = synth_scattering(J, D)
            Ib, tb, Ab, gb_, ob = synth_scattering(Jb, Db)
            Ib = Ib * Vb
            tla, tda = tdense(J)
            tlb, tdb = tdense(Jb)
            kpa, _ = teacher_keypoints(tla, a.kp, torch.ones_like(J[:, 0]))
            kpb = KG.transform_points(Hm, kpa)
            inb = (kpb[..., 0] > 8) & (kpb[..., 0] < w - 9) & (kpb[..., 1] > 8) & (kpb[..., 1] < h - 9)
        # step-0 safety: cosine-anneal LR over the time budget
        frac = min(1.0, (time.time() - t0) / total_s)
        for gi, base in zip(opt.param_groups, (1e-4, 5e-4)):
            gi["lr"] = base * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * frac))) * min(1.0, (it + 1) / 300)
        with torch.autocast("cuda", dtype=torch.float16):
            sa = student.dense(Ia)
            sb = student.dense(Ib)
        sa = {k: (v.float() if torch.is_tensor(v) else v) for k, v in sa.items()}
        sb = {k: (v.float() if torch.is_tensor(v) else v) for k, v in sb.items()}

        def vis(t):  # visibility weight per 8x8 cell
            v = t / (t + 0.12)
            return torch.ones_like(F.avg_pool2d(v, 8)) if a.no_visw else F.avg_pool2d(v, 8)

        va, vb = vis(ta), vis(tb) * (F.avg_pool2d(Vb.float(), 8) > 0.99)
        L = {}
        # (1) detector distillation (KL over 65 bins), visibility weighted
        def kl(sl, tl, v):
            k = (F.softmax(tl, 1) * (F.log_softmax(tl, 1) - F.log_softmax(sl, 1))).sum(1, keepdim=True)
            return (k * v).sum() / v.sum().clamp(min=1)
        L["det"] = kl(sa["logits"], tla, va) + kl(sb["logits"], tlb, vb)
        # (2) dense descriptor distillation to the clear-image teacher
        def dd(sd, td, v):
            return ((1 - (sd * td).sum(1, keepdim=True)) * v).sum() / v.sum().clamp(min=1)
        L["desc"] = dd(sa["desc"], tda, va) + dd(sb["desc"], tdb, vb)
        # (3) cross-view, cross-fog contrastive matching at teacher keypoints
        da = F.normalize(sample(sa["desc"], kpa), dim=-1)
        db = F.normalize(sample(sb["desc"], kpb), dim=-1)
        wa = sample_px(ta, kpa)[..., 0]
        wb = sample_px(tb, kpb)[..., 0]
        pw = torch.minimum(wa / (wa + 0.12), wb / (wb + 0.12))
        if a.no_visw:
            pw = torch.ones_like(pw)
        sim = torch.einsum("bkc,bnc->bkn", da, db) / 0.07
        mask = inb[:, None, :].float()
        sim = sim.masked_fill(mask == 0, -1e4)
        tgt = torch.arange(a.kp, device=dev)[None].expand(b, -1)
        ce1 = F.cross_entropy(sim.transpose(1, 2), tgt, reduction="none")
        ce2 = F.cross_entropy(sim.masked_fill(inb[:, :, None] == 0, -1e4), tgt, reduction="none")
        m = inb.float() * pw
        L["match"] = ((ce1 + ce2) * m).sum() / m.sum().clamp(min=1) * 0.5 * a.lam_match
        # (4) physics supervision of the stem
        if "t" in sa:
            vm = Vb.expand_as(tb)
            L["trans"] = (sa["t"] - ta).abs().mean() + (sb["t"] - tb).abs()[vm].mean() \
                + 0.5 * ((sa["g"].log() - ga.clamp(min=0.02).log()).abs().mean()
                         + (sb["g"].log() - gb_.clamp(min=0.02).log()).abs()[vm].mean()) \
                + (sa["o"] - oa).abs().mean() + (sb["o"] - ob).abs()[vm].mean()
        # (5) reliability
        if sa["rel"] is not None and a.rel_target == "match":
            with torch.no_grad():
                correct = (sim.argmax(-1) == tgt).float()
            ra = sample(sa["rel"], kpa)[..., 0].clamp(1e-4, 1 - 1e-4)
            L["rel"] = 0.3 * (F.binary_cross_entropy(ra, correct, reduction="none") * inb).sum() / inb.sum().clamp(min=1)
        elif sa["rel"] is not None:
            # scene-consistency: student's own detections on the fogged image; negatives = smoke texture / noise / glow
            rl = 0.0
            for s_, tl_, t_ in ((sa, tla, ta), (sb, tlb, tb)):
                with torch.no_grad():
                    skp, _ = teacher_keypoints(s_["logits"].detach(), 384, torch.ones_like(J[:, 0]))
                    tkp, tsc = teacher_keypoints(tl_, 768, torch.ones_like(J[:, 0]))
                    dmin = torch.cdist(skp, tkp).min(-1).values
                    vis_ = sample_px(t_, skp)[..., 0]
                    lab = ((dmin <= 4) & (vis_ > 0.25)).float()
                r_ = sample(s_["rel"], skp)[..., 0].clamp(1e-4, 1 - 1e-4)
                rl = rl + F.binary_cross_entropy(r_, lab)
            L["rel"] = 0.5 * rl
        loss = sum(L.values())
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        it += 1
        if it % 50 == 0:
            with torch.no_grad():
                acc = ((sim.argmax(-1) == tgt).float() * inb).sum() / inb.sum()
            rec = dict(it=it, min=(time.time() - t0) / 60, loss=loss.item(), acc=acc.item(), **{k: v.item() for k, v in L.items()})
            log.write(json.dumps(rec) + "\n"); log.flush()
            if it % 500 == 0:
                print(rec, flush=True)
        if it % 2000 == 0 or time.time() - t0 > total_s:
            torch.save(student.state_dict(), out / "last.pt")
        if time.time() - t0 > total_s:
            break
    torch.save(student.state_dict(), out / "last.pt")
    print("done", it)


if __name__ == "__main__":
    main()
