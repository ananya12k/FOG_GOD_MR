#!/usr/bin/env python3
"""FogGlue: fine-tune LightGlue to match through scattering media, with the feature extractor frozen.

Training signal (no test data; SubT-MRS clear training sequences only):
  * real-motion pairs (prep_pairs.py): both views fogged with INDEPENDENT physically based scattering
    realisations (fog.py, depth-dependent transmission, heterogeneous extinction, airlight, glow, sensor noise,
    auto-exposure). Supervision = correspondences of the pretrained matchers on the CLEAR pair
    (privileged clear-view supervision) + epipolar-certain non-matches (no keypoint near the epipolar line).
  * homography pairs from the training pool (exact correspondences), also independently fogged.
Loss: LightGlue's assignment NLL with deep supervision over all layers.
The detector/descriptor is the unchanged pretrained one, so the matcher is a drop-in replacement.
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
import torch.nn.functional as F

sys.path.insert(0, "/scratch/hanvitha/SLAM_Benchmark/scatterfeat")
from fog import synth_scattering  # noqa: E402
from lightglue import ALIKED, DISK, LightGlue  # noqa: E402
from lightglue.lightglue import filter_matches, normalize_keypoints  # noqa: E402
from lightglue.superpoint import sample_descriptors  # noqa: E402
from lightglue.superpoint import SuperPoint  # noqa: E402
from model import load_superpoint_from_onnx  # noqa: E402

ROOT = Path("/scratch/hanvitha/SLAM_Benchmark/scatterfeat")
ONNX = "/scratch/hanvitha/SLAM_Benchmark/Rover-SLAM/onnxmodel/superpoint.onnx"
H, W = 288, 512


def tmat(sx, sy, tx=0.0, ty=0.0):
    return np.array([[sx, 0, tx], [0, sy, ty], [0, 0, 1]], np.float64)


class VideoPairs:
    def __init__(self):
        zs = [np.load(f, allow_pickle=True) for f in sorted((ROOT / "data/pairs").glob("pairs_*.npz"))]
        self.a = np.concatenate([z["a"] for z in zs]); self.b = np.concatenate([z["b"] for z in zs])
        self.F = np.concatenate([z["F"] for z in zs]); self.P = np.concatenate([z["P"] for z in zs])
        print("video pairs:", len(self.a), "from", len(zs), "sequences", flush=True)
        self.dir = ROOT / "data/pairs/frames"

    def load(self, key):
        g = cv2.imread(str(self.dir / f"{key}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
        d = cv2.imread(str(self.dir / f"{key}_d.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535
        return g, d

    def sample(self):
        k = random.randrange(len(self.a))
        ga, da = self.load(self.a[k])
        gb, db = self.load(self.b[k])
        P = self.P[k].astype(np.float64)
        Fm = self.F[k].astype(np.float64)
        if random.random() < 0.5:   # swap roles
            ga, da, gb, db, P, Fm = gb, db, ga, da, P[:, [2, 3, 0, 1]], Fm.T
        Ta, Tb = tmat(W / ga.shape[1], H / ga.shape[0]), tmat(W / gb.shape[1], H / gb.shape[0])
        if random.random() < 0.5:   # horizontal flip of both views
            Ta, Tb = tmat(-1, 1, W - 1) @ Ta, tmat(-1, 1, W - 1) @ Tb
        def warp(img, T):
            return cv2.warpAffine(img, T[:2], (W, H), flags=cv2.INTER_AREA if T[0, 0] ** 2 < 1 else cv2.INTER_LINEAR)
        ga, da, gb, db = warp(ga, Ta), warp(da, Ta), warp(gb, Tb), warp(db, Tb)
        pa = (Ta @ np.c_[P[:, :2], np.ones(len(P))].T).T[:, :2]
        pb = (Tb @ np.c_[P[:, 2:], np.ones(len(P))].T).T[:, :2]
        Fm = np.linalg.inv(Tb).T @ Fm @ np.linalg.inv(Ta)
        g = random.uniform(0.7, 1.4)
        ga, gb = np.clip(ga ** g, 0, 1), np.clip(gb ** g * random.uniform(0.85, 1.15), 0, 1)
        return dict(kind="video", img=(ga, gb), depth=(da, db), pa=pa, pb=pb, F=Fm)


class LVSPairs:
    """Rendered-fog LVS pairs: the same trajectory is rendered at 4 fog levels, pixel-aligned, with GT poses.
    Student = foggy frames (k, k+d); privileged teacher = the CLEAR rendering of the same frames; F from GT poses."""
    LEVEL_P = {"none": 0.1, "light": 0.2, "mid": 0.3, "dense": 0.4}

    def __init__(self, worlds):
        sys.path.insert(0, "/scratch/hanvitha/SLAM_Benchmark/fair_benchmark")
        from common import SeqInput
        from scipy.spatial.transform import Rotation as Rot
        self.seqs = {}
        for w in worlds:
            for L in ("Short", "Medium", "Long"):
                sc = f"{w}{L}"
                q = {lv: SeqInput.load(f"LVS_{sc}_{lv}") for lv in self.LEVEL_P}
                g = np.loadtxt(q["none"].root / "gt_cam.txt")
                T = np.tile(np.eye(4), (len(g), 1, 1)); T[:, :3, :3] = Rot.from_quat(g[:, 4:8]).as_matrix(); T[:, :3, 3] = g[:, 1:4]
                c = q["none"].calib
                K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])
                self.seqs[sc] = dict(img={lv: q[lv].images for lv in q}, T=T, K=K)
        self.names = sorted(self.seqs)
        print("LVS training scenes:", self.names, flush=True)

    def sample(self):
        S = self.seqs[random.choice(self.names)]
        lv = random.choices(list(self.LEVEL_P), weights=list(self.LEVEL_P.values()))[0]
        N = len(S["T"]); d = random.randint(1, 4); k = random.randrange(0, N - d)
        if random.random() < 0.5:
            k, kb = k + d, k
        else:
            kb = k + d
        rd = lambda p: cv2.imread(p, cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
        Trel = np.linalg.inv(S["T"][kb]) @ S["T"][k]          # camera k -> camera kb (poses are camera-to-world)
        Rr, t = Trel[:3, :3], Trel[:3, 3]
        tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
        Ki = np.linalg.inv(S["K"])
        Fm = Ki.T @ tx @ Rr @ Ki
        return dict(kind="lvs", img=(rd(S["img"][lv][k]), rd(S["img"][lv][kb])),
                    clear=(rd(S["img"]["none"][k]), rd(S["img"]["none"][kb])), F=Fm, pa=np.zeros((0, 2)), pb=np.zeros((0, 2)),
                    moving=np.linalg.norm(t) > 1e-3)


class HomogPairs:
    def __init__(self):
        self.files = sorted(p for p in (ROOT / "data/train_pool").glob("*.png") if not p.stem.endswith("_d"))

    def sample(self):
        p = random.choice(self.files)
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
        d = cv2.imread(str(p.with_name(p.stem + "_d.png")), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535
        s = max(H / g.shape[0], W / g.shape[1]) * random.uniform(1.0, 1.3)
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        d = cv2.resize(d, (g.shape[1], g.shape[0]))
        y, x = random.randint(0, g.shape[0] - H), random.randint(0, g.shape[1] - W)
        g, d = g[y:y + H, x:x + W], d[y:y + H, x:x + W]
        src = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
        c = src.mean(0)
        ang, sc = random.uniform(-0.25, 0.25), random.uniform(0.8, 1.25)
        Rm = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
        dst = (src - c) @ Rm.T * sc + c + np.random.uniform(-1, 1, (4, 2)) * [W * 0.08, H * 0.08] + np.random.uniform(-1, 1, 2) * [W * 0.08, H * 0.08]
        Hm = cv2.getPerspectiveTransform(src, dst.astype(np.float32)).astype(np.float64)
        gb = cv2.warpPerspective(g, Hm, (W, H), flags=cv2.INTER_LINEAR)
        db = cv2.warpPerspective(d, Hm, (W, H), flags=cv2.INTER_LINEAR)
        ga = g
        gm = random.uniform(0.7, 1.4)
        return dict(kind="homog", img=(np.clip(ga ** gm, 0, 1), np.clip(gb ** gm * random.uniform(0.85, 1.15), 0, 1)), depth=(d, db), H=Hm,
                    valid_b=cv2.warpPerspective(np.ones_like(g), Hm, (W, H)) > 0.5)


def labels(kind, k0, k1, s, dev):
    """returns positives (P,2) long, unmatched0 mask, unmatched1 mask (bool), ignore everything else"""
    m, n = len(k0), len(k1)
    if kind == "homog":
        Hm = torch.tensor(s["H"], dtype=torch.float32, device=dev)
        p = torch.cat([k0, torch.ones(m, 1, device=dev)], 1) @ Hm.T
        w0 = p[:, :2] / p[:, 2:3]
        q = torch.cat([k1, torch.ones(n, 1, device=dev)], 1) @ torch.linalg.inv(Hm).T
        w1 = q[:, :2] / q[:, 2:3]
        d01 = torch.cdist(w0, k1)
        d10 = torch.cdist(w1, k0)
        nn01, nn10 = d01.min(1), d10.min(1)
        mutual = nn10.indices[nn01.indices] == torch.arange(m, device=dev)
        pos0 = mutual & (nn01.values < 3)
        pos = torch.stack([torch.where(pos0)[0], nn01.indices[pos0]], 1)
        inside0 = (w0[:, 0] >= 0) & (w0[:, 0] < W) & (w0[:, 1] >= 0) & (w0[:, 1] < H)
        inside1 = (w1[:, 0] >= 0) & (w1[:, 0] < W) & (w1[:, 1] >= 0) & (w1[:, 1] < H)
        un0 = (nn01.values > 5) | ~inside0
        un1 = (nn10.values > 5) | ~inside1
        return pos, un0, un1
    if len(s["pa"]) == 0:   # no teacher points (LVS distillation): only the epipolar-certain non-matches
        pos = torch.zeros((0, 2), dtype=torch.long, device=dev)
    else:
        pos = None
    pa = torch.tensor(s["pa"], dtype=torch.float32, device=dev)
    pb = torch.tensor(s["pb"], dtype=torch.float32, device=dev)
    if pos is not None:
        return pos, *epi_negatives(k0, k1, s, dev)
    da, db = torch.cdist(k0, pa), torch.cdist(k1, pb)       # student kp -> teacher points
    ta, tb = da.min(1), db.min(1)
    # student i <-> teacher t (within 2 px) <-> student j (within 2 px), mutual nearest on both sides
    best_a_for_t = da.min(0).indices                         # teacher t -> nearest student in A
    best_b_for_t = db.min(0).indices
    okA = (ta.values < 2) & (best_a_for_t[ta.indices] == torch.arange(m, device=dev))
    ia = torch.where(okA)[0]
    t = ta.indices[ia]
    jb = best_b_for_t[t]
    okB = (db[jb, t] < 2) & (tb.indices[jb] == t)
    pos = torch.stack([ia[okB], jb[okB]], 1)
    # epipolar-certain non-matches: no keypoint of the other view within 6 px of the epipolar line
    Fm = torch.tensor(s["F"], dtype=torch.float32, device=dev)
    x0 = torch.cat([k0, torch.ones(m, 1, device=dev)], 1)
    x1 = torch.cat([k1, torch.ones(n, 1, device=dev)], 1)
    l1 = x0 @ Fm.T                                           # lines in B
    l0 = x1 @ Fm                                             # lines in A
    d_in_b = (x1 @ l1.T).abs().T / l1[:, :2].norm(dim=1, keepdim=True).clamp(min=1e-6)     # (m, n)
    d_in_a = (x0 @ l0.T).abs() / l0[:, :2].norm(dim=1)[None].clamp(min=1e-6)            # (m, n)
    sym = torch.maximum(d_in_b, d_in_a)
    un0 = sym.min(1).values > 6
    un1 = sym.min(0).values > 6
    return pos, un0, un1


def sp_describe(sp, img, kp):
    """SuperPoint descriptors of image img (1,1,H,W) at keypoints kp (N,2) (same convention as SuperPoint.forward)"""
    x = sp.relu(sp.conv1a(img)); x = sp.relu(sp.conv1b(x)); x = sp.pool(x)
    x = sp.relu(sp.conv2a(x)); x = sp.relu(sp.conv2b(x)); x = sp.pool(x)
    x = sp.relu(sp.conv3a(x)); x = sp.relu(sp.conv3b(x)); x = sp.pool(x)
    x = sp.relu(sp.conv4a(x)); x = sp.relu(sp.conv4b(x))
    d = F.normalize(sp.convDb(sp.relu(sp.convDa(x))), p=2, dim=1)
    return sample_descriptors((kp - sp.coords_offset)[None], d, 8)[0].T


def epi_negatives(k0, k1, s, dev, thr=6.0):
    m, n = len(k0), len(k1)
    Fm = torch.tensor(s["F"], dtype=torch.float32, device=dev)
    x0 = torch.cat([k0, torch.ones(m, 1, device=dev)], 1)
    x1 = torch.cat([k1, torch.ones(n, 1, device=dev)], 1)
    l1 = x0 @ Fm.T
    l0 = x1 @ Fm
    d_in_b = (x1 @ l1.T).abs().T / l1[:, :2].norm(dim=1, keepdim=True).clamp(min=1e-6)
    d_in_a = (x0 @ l0.T).abs() / l0[:, :2].norm(dim=1)[None].clamp(min=1e-6)
    sym = torch.maximum(d_in_b, d_in_a)
    return sym.min(1).values > thr, sym.min(0).values > thr


def run_layers(lg, f0, f1):
    k0 = normalize_keypoints(f0["keypoints"], f0["image_size"])
    k1 = normalize_keypoints(f1["keypoints"], f1["image_size"])
    d0, d1 = lg.input_proj(f0["descriptors"].detach()), lg.input_proj(f1["descriptors"].detach())
    e0, e1 = lg.posenc(k0), lg.posenc(k1)
    out = []
    for i in range(lg.conf.n_layers):
        d0, d1 = lg.transformers[i](d0, d1, e0, e1)
        out.append(lg.log_assignment[i](d0, d1)[0])
    return out


def nll(scores, pos, un0, un1):
    s = scores[0].float()
    m, n = s.shape[0] - 1, s.shape[1] - 1
    lp = -s[pos[:, 0], pos[:, 1]].mean() if len(pos) else s.new_zeros(())
    l0 = -s[:m, n][un0].mean() if un0.any() else s.new_zeros(())
    l1 = -s[m, :n][un1].mean() if un1.any() else s.new_zeros(())
    return lp + 0.5 * (l0 + l1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--feat", default="aliked", choices=["aliked", "superpoint", "disk"])
    ap.add_argument("--minutes", type=float, default=150)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--p-video", type=float, default=0.6, help="fraction of real-motion pairs (rest homography)")
    ap.add_argument("--no-fog", action="store_true", help="ablation: same recipe on clear images")
    ap.add_argument("--kp", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--distill", action="store_true",
                    help="clear-view distillation: targets = frozen pretrained matcher on CLEAR descriptors at the same keypoints")
    ap.add_argument("--lvs-worlds", default="", help="train on LVS rendered-fog pairs of these worlds (e.g. Cabin,Forest)")
    ap.add_argument("--t-match", type=float, default=0.2, help="teacher match confidence for a positive")
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = "cuda"
    out = ROOT / "runs" / a.name
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(a), open(out / "args.json", "w"), indent=1)
    if a.feat == "superpoint":
        ext = load_superpoint_from_onnx(SuperPoint(max_num_keypoints=a.kp), ONNX).to(dev).eval()
        extract = lambda g: ext({"image": g})
    else:
        ext = (ALIKED(max_num_keypoints=a.kp, detection_threshold=0.0) if a.feat == "aliked" else DISK(max_num_keypoints=a.kp)).to(dev).eval()
        extract = lambda g: ext.extract(g.repeat(1, 3, 1, 1))
    if a.feat == "superpoint":
        describe = lambda g, kp: sp_describe(ext, g, kp)
    else:
        describe = lambda g, kp: ext.describe(kp[None], g.repeat(1, 3, 1, 1))[0]
    lg = LightGlue(features=a.feat, depth_confidence=-1, width_confidence=-1).to(dev).train()
    teacher = LightGlue(features=a.feat, depth_confidence=-1, width_confidence=-1).to(dev).eval() if a.distill else None
    opt = torch.optim.AdamW(lg.parameters(), lr=a.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler()
    vids, homs = (VideoPairs() if a.p_video > 0 and not a.lvs_worlds else None), HomogPairs()
    lvs = LVSPairs(a.lvs_worlds.split(",")) if a.lvs_worlds else None
    t0, step, log = time.time(), 0, open(out / "train_log.txt", "a")
    total = a.minutes * 60
    last_ck = t0
    stats = []
    while time.time() - t0 < total:
        frac = (time.time() - t0) / total
        lr = a.lr * min(1.0, (step + 1) / 300) * (0.5 * (1 + math.cos(math.pi * frac)) * 0.98 + 0.02)
        for gparam in opt.param_groups:
            gparam["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(a.bs):
            if lvs is not None:
                s = lvs.sample()
                if not s["moving"]:
                    continue
                I = torch.from_numpy(np.stack(s["img"])[:, None]).float().to(dev)      # real rendered fog
                J = torch.from_numpy(np.stack(s["clear"])[:, None]).float().to(dev)    # clear rendering (teacher only)
            else:
                s = vids.sample() if random.random() < a.p_video else homs.sample()
                J = torch.from_numpy(np.stack(s["img"])[:, None]).float().to(dev)
                D = torch.from_numpy(np.stack(s["depth"])[:, None]).float().to(dev)
            if lvs is not None:
                pass
            elif not a.no_fog:
                with torch.no_grad():
                    I = synth_scattering(J, D, p_clear=0.15)[0]
            else:
                I = J
            with torch.no_grad():
                f0, f1 = extract(I[0:1]), extract(I[1:2])
            for f in (f0, f1):
                f["image_size"] = torch.tensor([[I.shape[-1], I.shape[-2]]], device=dev, dtype=torch.float32)
            k0, k1 = f0["keypoints"][0], f1["keypoints"][0]
            if len(k0) < 16 or len(k1) < 16:
                continue
            pos, un0, un1 = labels(s["kind"], k0, k1, s, dev)
            if a.distill:
                with torch.no_grad():
                    td0 = dict(f0, descriptors=describe(J[0:1], k0)[None]); td1 = dict(f1, descriptors=describe(J[1:2], k1)[None])
                    with torch.autocast("cuda", dtype=torch.float16):
                        ST = run_layers(teacher, td0, td1)[-1].float()
                    tm0, _, ts0, _ = filter_matches(ST, a.t_match)
                    tm0, ts0 = tm0[0], ts0[0]
                    ii = torch.where(tm0 > -1)[0]; jj = tm0[ii]
                    # keep teacher matches that the known geometry does not contradict
                    gt_ok = torch.zeros(len(ii), dtype=torch.bool, device=dev)
                    if s["kind"] == "homog":
                        Hm = torch.tensor(s["H"], dtype=torch.float32, device=dev)
                        pw = torch.cat([k0[ii], torch.ones(len(ii), 1, device=dev)], 1) @ Hm.T
                        gt_ok = (pw[:, :2] / pw[:, 2:3] - k1[jj]).norm(dim=1) < 3
                    else:
                        Fm = torch.tensor(s["F"], dtype=torch.float32, device=dev)
                        x0 = torch.cat([k0[ii], torch.ones(len(ii), 1, device=dev)], 1); x1 = torch.cat([k1[jj], torch.ones(len(jj), 1, device=dev)], 1)
                        l1 = x0 @ Fm.T; l0 = x1 @ Fm
                        e = torch.maximum((x1 * l1).sum(1).abs() / l1[:, :2].norm(dim=1), (x0 * l0).sum(1).abs() / l0[:, :2].norm(dim=1))
                        gt_ok = e < (1.5 if s["kind"] == "lvs" else 2)
                    pos = torch.stack([ii[gt_ok], jj[gt_ok]], 1)
                    m, n = ST.shape[1] - 1, ST.shape[2] - 1
                    un0 = (un0 | (ST[0, :m, n].exp() > 0.5)); un1 = (un1 | (ST[0, m, :n].exp() > 0.5))
                    un0[pos[:, 0]] = False; un1[pos[:, 1]] = False
            if len(pos) < 8:
                continue
            with torch.autocast("cuda", dtype=torch.float16):
                layers = run_layers(lg, f0, f1)
            L = sum(nll(sc, pos, un0, un1) for sc in layers) / len(layers)
            scaler.scale(L / a.bs).backward()
            loss_acc += float(L) / a.bs
            with torch.no_grad():   # final-layer precision / recall on this pair
                sc = layers[-1][0].float()
                mm, nn_ = sc.shape[0] - 1, sc.shape[1] - 1
                m0 = sc[:mm, :nn_].argmax(1); m1 = sc[:mm, :nn_].argmax(0)
                mutual = m1[m0] == torch.arange(mm, device=dev)
                conf = sc[:mm, :nn_].max(1).values.exp() > 0.1
                pred = mutual & conf
                gt = torch.full((mm,), -1, device=dev, dtype=torch.long); gt[pos[:, 0]] = pos[:, 1]
                tp = (pred & (m0 == gt)).sum().item()
                fp = (pred & (gt >= 0) & (m0 != gt)).sum().item() + (pred & un0).sum().item()
                stats.append((tp, fp, len(pos), s["kind"]))
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(lg.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        step += 1
        if step % 50 == 0:
            tp = sum(x[0] for x in stats); fp = sum(x[1] for x in stats); npos = sum(x[2] for x in stats)
            msg = f"step {step} t={(time.time()-t0)/60:.1f}m lr={lr:.2e} loss={loss_acc:.3f} prec={tp/max(tp+fp,1):.3f} rec={tp/max(npos,1):.3f}"
            print(msg, flush=True); log.write(msg + "\n"); log.flush(); stats = []
        if time.time() - last_ck > 900:
            torch.save(lg.state_dict(), out / "last.pt"); last_ck = time.time()
    torch.save(lg.state_dict(), out / "last.pt")
    print("done", step, flush=True)


if __name__ == "__main__":
    main()
