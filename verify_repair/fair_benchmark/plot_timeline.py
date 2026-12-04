#!/usr/bin/env python3
"""Per-frame timeline: global error (Sim3-aligned) per method/run with visibility shading,
plus success curves. Missing poses are drawn as a red rug (failures)."""
import argparse
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import RESULTS, SeqInput  # noqa: E402
from evaluate import visibility_classes  # noqa: E402

COLORS = {"sp_sin": "#8c564b", "scatterpoint_v3": "#e377c2", "droid": "#1f77b4", "orb": "#2ca02c", "rover": "#ff7f0e", "scatterpoint": "#d62728", "plainft": "#9467bd"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="SmokeRoom_s2")
    ap.add_argument("--methods", nargs="+", default=["droid", "orb", "rover", "plainft", "scatterpoint"])
    a = ap.parse_args()
    seq = SeqInput.load(a.seq)
    t = seq.timestamps - seq.timestamps[0]
    cls = visibility_classes(seq.labels(), seq.meta["fps"])
    ms = [m for m in a.methods if (RESULTS / a.seq / m).exists()]
    fig, axes = plt.subplots(len(ms) + 1, 1, figsize=(14, 2.0 * (len(ms) + 1)), sharex=True)
    for ax in axes:
        for c, col in [(1, "#bbbbbb"), (2, "#777777")]:
            on = cls == c
            edges = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
            for s, e in zip(edges[::2], edges[1::2]):
                ax.axvspan(t[s], t[min(e, len(t) - 1)], color=col, alpha=0.35, lw=0)
    for ax, m in zip(axes, ms):
        for run in sorted((RESULTS / a.seq / m).glob("run_*")):
            f = run / "eval_errors.npy"
            if not f.exists():
                continue
            e = np.load(f)
            ax.plot(t, np.where(np.isfinite(e), e, np.nan), lw=0.7, color=COLORS.get(m, "k"), alpha=0.8)
            miss = ~np.isfinite(e)
            ax.plot(t[miss], np.full(miss.sum(), -0.15 - 0.1 * int(run.name[-1])), "|", color="red", ms=3)
        ax.set_ylim(-0.5, 3)
        ax.set_ylabel(f"{m}\nerr (m)")
    lab = seq.labels()
    axes[-1].plot(t, lab["dcp_transmission"].values, color="k", lw=0.7)
    axes[-1].set_ylabel("DCP t")
    axes[-1].set_xlabel("time (s)   [light grey: smoke, dark grey: dense smoke, red ticks: no pose]")
    plt.tight_layout()
    out = RESULTS / a.seq / "timeline.png"
    plt.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
