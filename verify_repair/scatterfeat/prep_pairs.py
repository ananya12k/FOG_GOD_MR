#!/usr/bin/env python3
"""Real-motion training pairs for the fog-robust matcher (FogGlue).

Source: the clear NON-TEST SubT-MRS training sequences (same list as prep_train_data.py). SmokeRoom (real-smoke
test) and LVS (rendered-fog test) are never used. For each pair (i, i+g) of rectified frames we store
  * the clear grey images and a relative depth map (Depth-Anything-V2-Small; only drives the synthetic fog),
  * teacher correspondences: SuperPoint+LightGlue and ALIKED+LightGlue (pretrained) on the CLEAR images,
    kept only if consistent with one fundamental matrix (MAGSAC, 1 px), plus that F.
At training time both views are fogged independently and the matcher is supervised with these clear-view
correspondences (privileged clear-view supervision). Output: data/pairs/{frames/*.png, pairs.npz}
"""
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, "/scratch/hanvitha/SLAM_Benchmark/scatterfeat")
from prep_train_data import TRAIN_SEQS, frames_of  # noqa: E402
from lightglue import ALIKED, LightGlue, SuperPoint  # noqa: E402

OUT = Path("/scratch/hanvitha/SLAM_Benchmark/scatterfeat/data/pairs")
W = 512                     # working width
GAPS = (1, 2, 4, 8)
PER_SEQ = 700


def main():
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    dev = "cuda"
    proc = AutoImageProcessor.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf")
    dnet = AutoModelForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Small-hf").to(dev).eval().half()
    ex = {"superpoint": SuperPoint(max_num_keypoints=2048).to(dev).eval(), "aliked": ALIKED(max_num_keypoints=2048, detection_threshold=0.0).to(dev).eval()}
    lg = {k: LightGlue(features=k).to(dev).eval() for k in ex}
    (OUT / "frames").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(zlib.crc32(" ".join(sys.argv[1:]).encode()))
    cache = {}
    recs = []

    def frame(seq, files, maps, keep, i):
        key = f"{seq}_{i:06d}"
        if key in cache:
            return key, cache[key]
        im = cv2.imread(str(files[i]), cv2.IMREAD_COLOR)
        if maps is not None:
            im = cv2.remap(im, maps[0], maps[1], cv2.INTER_LINEAR)
            im = im[: int(im.shape[0] * keep)]
        s = W / im.shape[1]
        im = cv2.resize(im, (W, int(round(im.shape[0] * s)) // 8 * 8), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        with torch.no_grad():
            inp = proc(images=[cv2.cvtColor(im, cv2.COLOR_BGR2RGB)], return_tensors="pt").to(dev)
            dsp = dnet(pixel_values=inp["pixel_values"].half()).predicted_depth.float()
            dsp = torch.nn.functional.interpolate(dsp[None], size=g.shape, mode="bilinear")[0, 0].cpu().numpy()
        dsp = (dsp - np.percentile(dsp, 1)) / max(np.percentile(dsp, 99) - np.percentile(dsp, 1), 1e-6)
        depth = 1.0 / (np.clip(dsp, 0, 1) + 0.08)
        depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-6)
        cv2.imwrite(str(OUT / "frames" / f"{key}.png"), g)
        cv2.imwrite(str(OUT / "frames" / f"{key}_d.png"), (depth * 65535).astype(np.uint16))
        t = torch.from_numpy(g).float().div(255)[None, None].to(dev)
        with torch.no_grad():
            f = {"superpoint": ex["superpoint"]({"image": t}), "aliked": ex["aliked"].extract(t.repeat(1, 3, 1, 1))}
        for k in f:
            f[k]["image_size"] = torch.tensor([[g.shape[1], g.shape[0]]], device=dev)
        cache.clear() if len(cache) > 64 else None
        cache[key] = (g, f)
        return key, cache[key]

    seqs = [a for a in sys.argv[1:]] or TRAIN_SEQS
    for seq in seqs:
        files, maps, keep = frames_of(seq)
        n = 0
        starts = rng.permutation(np.arange(0, len(files) - max(GAPS) - 1, 3))
        for i in starts:
            if n >= PER_SEQ:
                break
            gap = int(rng.choice(GAPS))
            try:
                ka, (ga, fa) = frame(seq, files, maps, keep, int(i))
                kb, (gb, fb) = frame(seq, files, maps, keep, int(i) + gap)
            except Exception as e:  # unreadable / degenerate frame
                print("skip", i, repr(e)[:80]); continue
            if ga.std() < 12 or gb.std() < 12:
                continue
            P = []
            with torch.no_grad():
                for k in ex:
                    m = lg[k]({"image0": fa[k], "image1": fb[k]})["matches"][0].cpu().numpy()
                    P.append(np.hstack([fa[k]["keypoints"][0].cpu().numpy()[m[:, 0]], fb[k]["keypoints"][0].cpu().numpy()[m[:, 1]]]))
            P = np.vstack(P).astype(np.float64)
            if len(P) < 60:
                continue
            if np.median(np.linalg.norm(P[:, :2] - P[:, 2:], axis=1)) < 1.5:   # static pair: nothing to learn
                continue
            try:
                F, mask = cv2.findFundamentalMat(P[:, :2], P[:, 2:], cv2.USAC_MAGSAC, 1.0, 0.9999, 10000)
            except cv2.error:
                continue
            if F is None or F.shape != (3, 3) or mask.sum() < 50:
                continue
            P = P[mask.ravel() > 0]
            recs.append(dict(a=ka, b=kb, gap=gap, P=P.astype(np.float32), F=F.astype(np.float32)))
            n += 1
        print(seq, "pairs", n, flush=True)
    Pobj = np.empty(len(recs), dtype=object)
    for j, r in enumerate(recs):
        Pobj[j] = r["P"]
    np.savez_compressed(OUT / ("pairs.npz" if len(seqs) > 1 else f"pairs_{seqs[0]}.npz"), a=np.array([r["a"] for r in recs]), b=np.array([r["b"] for r in recs]),
                        gap=np.array([r["gap"] for r in recs]), F=np.stack([r["F"] for r in recs]),
                        P=Pobj)
    print("total", len(recs))


if __name__ == "__main__":
    main()
