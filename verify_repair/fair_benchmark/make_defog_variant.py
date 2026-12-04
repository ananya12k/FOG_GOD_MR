#!/usr/bin/env python3
"""Derived input <seq>__dfg for OUR method only: frames passed through the learned DefogNet front-end
(scatterfeat/train_defog.py). Baselines always read the raw frames. Same frames, timestamps, calibration, GT.
Model choice is fixed by protocol: LVS world W uses dfg_no<W> (never trained on W); every other sequence uses
dfg_all (trained on LVS + SubT TRAINING frames; SmokeRoom never seen).
Usage: make_defog_variant.py <seq> [<seq> ...]
"""
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, "/scratch/hanvitha/SLAM_Benchmark/scatterfeat")
from common import INPUTS, SeqInput  # noqa: E402
from train_defog import DefogNet  # noqa: E402
RUNS_DIR = __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "scatterfeat", "runs")  # FogFeat checkpoints: verify_repair/scatterfeat/runs/<name>/last.pt

RUNS = Path(RUNS_DIR)


def model_for(seqid):
    if seqid.startswith("LVS_"):
        w = next(x for x in ("Cabin", "Forest", "Temple") if seqid.startswith(f"LVS_{x}"))
        return f"dfg_no{w}"
    return "dfg_all"


@torch.no_grad()
def main(seqid, dev="cuda"):
    seq = SeqInput.load(seqid)
    out = INPUTS / f"{seqid}__dfg"
    if (out / "manifest.csv").exists():
        print("exists", out); return
    m = model_for(seqid)
    net = DefogNet().to(dev).eval()
    net.load_state_dict(torch.load(RUNS / m / "last.pt", map_location=dev))
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for t, p in zip(seq.timestamps, seq.images):
        im = cv2.cvtColor(cv2.imread(p, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(im).permute(2, 0, 1)[None].float().div(255).to(dev)
        J = net(x)[0][0].permute(1, 2, 0).cpu().numpy()
        q = out / "images" / Path(p).name
        cv2.imwrite(str(q), cv2.cvtColor((J * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
        rows.append(f"{t:.6f},{q}")
    for f in ("calib.json", "gt_cam.txt", "labels.csv"):
        if (seq.root / f).exists():
            shutil.copy(seq.root / f, out / f)
    meta = json.loads((seq.root / "meta.json").read_text()) if (seq.root / "meta.json").exists() else {}
    meta.update(variant="dfg", base_seq=seqid, defog_model=m)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    (out / "manifest.csv").write_text("\n".join(rows) + "\n")  # written last: marks the sequence complete
    print("wrote", out, len(rows), m)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        main(s)
