#!/usr/bin/env python3
"""Derived input sequence <seq>__<variant> for OUR method only (baselines always read the raw frames).

Same frames, timestamps, calibration and GT; images pass through a training-free photometric
normalisation that is a component of our pipeline. DROID weights/code are untouched.

Variants
  sin   : scattering-invariant normalisation (local affine, noise-floored) on luminance, replicated to 3 ch
  sinc  : same, per colour channel
Under I = t*J + A(1-t) with t, A smooth at scale sigma, (I - mu)/s is invariant to (t, A).
"""
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

from common import INPUTS, SeqInput


def sin(ch, sigma=16.0, k=3.0, eps=2.0 / 255):
    I = ch.astype(np.float32) / 255
    mu = cv2.GaussianBlur(I, (0, 0), sigma)
    s = np.sqrt(np.maximum(cv2.GaussianBlur(I * I, (0, 0), sigma) - mu * mu, 0))
    hp = I - cv2.GaussianBlur(I, (0, 0), 1.0)
    sn = 1.4826 * np.median(np.abs(hp - np.median(hp)))
    z = (I - mu) / (s + k * sn + eps)
    return (np.clip(0.5 + 0.18 * z, 0, 1) * 255).astype(np.uint8)


def apply(im, variant):
    if variant == "sin":
        g = sin(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
        return cv2.merge([g, g, g])
    if variant == "sinc":
        return cv2.merge([sin(c) for c in cv2.split(im)])
    raise ValueError(variant)


def main(seqid, variant):
    seq = SeqInput.load(seqid)
    out = INPUTS / f"{seqid}__{variant}"
    if (out / "manifest.csv").exists():
        print("exists", out); return
    (out / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for t, p in zip(seq.timestamps, seq.images):
        q = out / "images" / Path(p).name
        cv2.imwrite(str(q), apply(cv2.imread(p, cv2.IMREAD_COLOR), variant))
        rows.append(f"{t:.6f},{q}")
    for f in ("calib.json", "gt_cam.txt", "labels.csv"):
        if (seq.root / f).exists():
            shutil.copy(seq.root / f, out / f)
    meta = json.loads((seq.root / "meta.json").read_text()) if (seq.root / "meta.json").exists() else {}
    meta.update(variant=variant, base_seq=seqid)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    (out / "manifest.csv").write_text("\n".join(rows) + "\n")  # written last: marks the sequence complete
    print("wrote", out, len(rows))


if __name__ == "__main__":
    v = sys.argv[1]
    for s in sys.argv[2:]:
        main(s, v)
