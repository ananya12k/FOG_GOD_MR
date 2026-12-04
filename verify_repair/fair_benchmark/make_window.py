#!/usr/bin/env python3
"""Sub-sequence input <seq>__w<a>_<b> (frames a..b inclusive, same images/calib/GT) for local re-tracking."""
import json, shutil, sys
from common import INPUTS, SeqInput
seqid, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
seq = SeqInput.load(seqid)
out = INPUTS / f"{seqid}__w{a}_{b}"
out.mkdir(parents=True, exist_ok=True)
rows = (seq.root / "manifest.csv").read_text().splitlines()
rows = [r for r in rows if r.strip()][a:b + 1]
for f in ("calib.json", "gt_cam.txt", "labels.csv"):
    if (seq.root / f).exists():
        shutil.copy(seq.root / f, out / f)
meta = json.loads((seq.root / "meta.json").read_text()) if (seq.root / "meta.json").exists() else {}
meta.update(window=[a, b], base_seq=seqid)
(out / "meta.json").write_text(json.dumps(meta, indent=2))
if (seq.root / "labels.csv").exists():
    lab = (seq.root / "labels.csv").read_text().splitlines()
    (out / "labels.csv").write_text("\n".join([lab[0]] + lab[1 + a:b + 2]) + "\n")
(out / "manifest.csv").write_text("\n".join(rows) + "\n")
print(out.name, len(rows))
