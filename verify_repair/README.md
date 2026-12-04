# Verify-and-Repair Monocular SLAM through Smoke and Fog

Code for the report in [`report/REPORT.pdf`](report/REPORT.pdf) (LaTeX source in `report/`).

A frozen DROID-SLAM tracker runs on the raw frames; our modules check every step against
independent two-view geometry from the same video and repair only what the evidence rejects.
The blind interval inside dense smoke is detected from geometry and handled as one Sim(3) break.
FogFeat, a keypoint detector distilled from clear views, keeps verified correspondences inside smoke.
FogFeat is trained **only on SubT-MRS** clean frames with synthetic volumetric smoke.

## Layout
| path | contents |
|---|---|
| `fair_benchmark/` | benchmark harness (identical inputs for all methods), our pipeline (verify-and-repair, GapSLAM, no-revisit scale modules, evidence-weighted bridging), evaluation and report figures |
| `scatterfeat/` | FogFeat training (`train_feat.py`), synthetic smoke generators (`fog_vol.py`, `fog.py`), training-data preparation |
| `subt-mrs-slam-benchmark/` | runners for ORB-SLAM3 / Rover-SLAM / DROID-SLAM on SubT-MRS |
| `third_party/` | upstream URLs + commits of the baselines and the patches applied (see below) |
| `hf_release/` | model card and training args for the Hugging Face checkpoint |
| `scripts/download_fogfeat.py` | downloads the FogFeat checkpoint into `scatterfeat/runs/fs_vhs_s0/` |
| `report/` | report source (`main.tex`, figures) and PDF |

## Setup
1. Clone the baselines at the commits in `third_party/UPSTREAM.txt` next to this repo
   (`DROID-SLAM/`, `ORB_SLAM3/`, `Rover-SLAM/`) and apply `third_party/patches/<name>.patch`
   (`git apply`). The DROID-SLAM patch only reduces GPU memory on long sequences (buffers moved to
   CPU in the backend, smaller chunk size); the ORB-SLAM3 / Rover-SLAM patches add trajectory and
   per-frame statistics export. Tracking algorithms and parameters are unchanged.
2. Download the DROID-SLAM weights (`droid.pth`) as described upstream.
3. Download SubT-MRS (SmokeRoom for testing; Long_Corridor, Multi_Floor, BlockLiDAR, BlockVisual,
   FlashLight, OutdoorNight, Endofworld for FogFeat training).
4. FogFeat checkpoint, hosted at [huggingface.co/Hanvitha-51/fogfeat](https://huggingface.co/Hanvitha-51/fogfeat).
   Run `python scripts/download_fogfeat.py`; it saves `last.pt` and `args.json` to
   **`scatterfeat/runs/fs_vhs_s0/`** (inside `verify_repair/`), which is where `tri_matches.py`,
   `loop_close.py` and `fs_seq.sh` load it from. Manual alternative:
   `wget -O scatterfeat/runs/fs_vhs_s0/last.pt https://huggingface.co/Hanvitha-51/fogfeat/resolve/main/last.pt`.
5. Python environments: DROID-SLAM's own environment for the tracker; a second environment with
   PyTorch, OpenCV, LightGlue and `huggingface_hub` for the feature / repair modules.

Checkpoint paths are relative to this folder. Other data and environment paths are still absolute
(`/scratch/hanvitha/SLAM_Benchmark/...`) in several scripts; set them to your checkout location before running.

## Running
```bash
cd fair_benchmark
python prepare_subt.py ...              # build per-sequence manifests (identical frames for all methods)
python droid_runner.py --seq SmokeRoom_s2 --out results/SmokeRoom_s2/droid/run_01
./fs_seq.sh SmokeRoom_s2 fs_vhs_s0      # FogFeat caches, verify-and-repair, gap / no-revisit modules
python evaluate.py --seq SmokeRoom_s2   # success-AUC (LSQ and robust Sim(3))
```
Training FogFeat: `cd scatterfeat && python train_feat.py` with the arguments in `hf_release/args.json`.

## Protocol
Baselines are the original pipelines on the raw frames (no preprocessing). Three runs per sequence;
failed runs count. Ground truth is used only for evaluation and for diagnostics marked as such.
