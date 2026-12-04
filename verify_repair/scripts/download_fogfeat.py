#!/usr/bin/env python3
"""Download the FogFeat checkpoint from Hugging Face into scatterfeat/runs/<name>/last.pt.
Usage: python scripts/download_fogfeat.py [--repo HF_USER/fogfeat] [--name fs_vhs_s0]"""
import argparse
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="HF_USER/fogfeat")  # TODO: set after uploading
ap.add_argument("--name", default="fs_vhs_s0")
a = ap.parse_args()
dst = Path(__file__).resolve().parents[1] / "scatterfeat" / "runs" / a.name
dst.mkdir(parents=True, exist_ok=True)
for f in ("last.pt", "args.json"):
    shutil.copy(hf_hub_download(a.repo, f), dst / f)
print("saved to", dst)
