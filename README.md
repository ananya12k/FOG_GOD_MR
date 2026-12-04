# FOG_GOD_MR_Project

**Can monocular visual SLAM keep working in fog and smoke?** The project has two stages.

1. **Defogging (mid-evaluation, `defogging/`, `slam/droid/`).** We add physically based synthetic fog to real and
   simulated video, remove it with a temporal defogging network, and measure whether DROID-SLAM trajectories
   improve. Trajectory accuracy (ATE), not PSNR, is the measure of success. Finding: better-looking frames did
   not give better trajectories.
2. **Verify-and-repair SLAM and FogFeat (final, `verify_repair/`).** Instead of changing the images, a frozen
   DROID-SLAM tracker runs on the raw frames and is checked step by step against independent two-view geometry;
   it is repaired only where the evidence rejects it, and the blind interval inside dense smoke is handled as one
   Sim(3) break. FogFeat is a keypoint detector distilled from clear views, trained only on SubT-MRS frames with
   synthetic volumetric smoke, that keeps verified correspondences inside smoke. Tested on real smoke
   (SubT-MRS SmokeRoom). Details, setup and the report: [`verify_repair/README.md`](verify_repair/README.md).
   The FogFeat checkpoint is on Hugging Face; see [FogFeat checkpoint](#fogfeat-checkpoint) below.

## FogFeat checkpoint

The trained FogFeat weights are not stored in git; they are on Hugging Face.

| | |
|---|---|
| Hugging Face repo | [huggingface.co/Hanvitha-51/fogfeat](https://huggingface.co/Hanvitha-51/fogfeat) |
| Files | `last.pt` (2.7 MB, PyTorch `state_dict` of the FogFeat/ALIKED network), `args.json` (training arguments), `train_log.txt` |
| Direct link | https://huggingface.co/Hanvitha-51/fogfeat/resolve/main/last.pt |
| Where the code expects it | **`verify_repair/scatterfeat/runs/fs_vhs_s0/last.pt`** |
| Model name in commands | `fs_vhs_s0` (e.g. `./fs_seq.sh SmokeRoom_s2 fs_vhs_s0`, `tri_matches.py --featw=fs_vhs_s0`) |

Download it (either way puts it in the path above):

```bash
python verify_repair/scripts/download_fogfeat.py
# or, without Python:
mkdir -p verify_repair/scatterfeat/runs/fs_vhs_s0
wget -O verify_repair/scatterfeat/runs/fs_vhs_s0/last.pt https://huggingface.co/Hanvitha-51/fogfeat/resolve/main/last.pt
```

`verify_repair/scatterfeat/runs/` is in `.gitignore`, so the checkpoint is never committed by accident.

## Repository layout

| Folder | What it does |
|---|---|
| `defogging/` | Training launchers, fine-tuning data builder, image-quality and ORB-feature evaluation |
| `slam/droid/` | DROID-SLAM install, per-clip run and scoring, full experiment matrix, summary |
| `results/` | Result tables from the mid-evaluation |
| `verify_repair/` | Final stage: verify-and-repair SLAM, FogFeat training, benchmark harness for DROID-SLAM / ORB-SLAM3 / Rover-SLAM, final report |

### `defogging/`

| File | Purpose |
|---|---|
| `run_drivedefog_6mor.sh` | Base training on driving fog (MOR 50–300 m, 40 epochs, 4 GPUs) and test evaluation. |
| `run_ft_eow_mf_all.sh` | Inference before fine-tuning, 5-epoch fine-tune on EOW + MF with driving replay, inference after, before/after report. |
| `build_ft_domains.py` | Builds the fine-tuning data view (symlinks): EOW/MF frame ranges with gaps between train/val/test, plus driving replay clips. |
| `ft_lr.py` | Computes the learning rate that gives the intended fine-tuning LR after the scheduler resumes. |
| `compute_defog_class_weights.py` | Class weights for the segmentation loss. |
| `eval_edfog_test.py` | PSNR/SSIM of the defogger on held-out frames; optionally saves the defogged frames that SLAM consumes. |
| `eval_orb_proxy.py` | Fast feature-level check: ORB matches surviving RANSAC between frame pairs (clean, foggy, defogged). Not ORB-SLAM. |
| `foggy_baseline.py` | PSNR/SSIM of the undefogged foggy input on the same frames, as the "no defogging" baseline. |



### `slam/droid/`

| File | Purpose |
|---|---|
| `install_droid.sh`, `install_droid2.sh` | Build DROID-SLAM (CUDA extensions) in a virtualenv and fetch `droid.pth`. The second script finishes the build without pip build isolation. |
| `droid_clip.py` | Runs monocular DROID-SLAM on one image folder and scores it with `evo` (APE, translation, Sim(3) alignment with scale correction). MF fisheye frames are rectified to a 640×480 pinhole view first. Writes `metrics.json` and the TUM trajectory. |
| `run_droid_all.py` | Full matrix: 2 sequences × {clean, foggy, defogged-base, defogged-fine-tuned} × 4 fog levels × 3 runs = 78 runs, one worker per GPU. Finished runs are skipped. |
| `summarize_droid.py` | Collects all runs into `droid_runs.csv` and `droid_summary.csv` (median ATE over runs). |

### `results/`

| File | Contents |
|---|---|
| `droid_summary.csv` | DROID-SLAM ATE RMSE per sequence, condition and fog level (median, min, max of 3 runs). |
| `droid_runs.csv` | Every individual DROID-SLAM run. |
| `before_after_report.txt` | Defogger PSNR/SSIM on EOW and MF, before vs after fine-tuning. |
| `foggy_baseline.csv` | PSNR/SSIM of foggy, base-defogged and fine-tuned-defogged frames against clean. |

## Results

### Final: real smoke (SubT-MRS SmokeRoom)

Success-AUC (higher is better; least-squares / robust Sim(3) alignment), mean of three runs, failed runs counted.
All baselines are the original pipelines on the raw frames.

| Sequence | DROID-SLAM | ORB-SLAM3 | Rover-SLAM | Ours (verify-and-repair) |
|---|---:|---:|---:|---:|
| SmokeRoom s1 | 0.001 / 0.001 | 0.533 / 0.532 | 0.085 / 0.509 | **0.692 / 0.797** |
| SmokeRoom s2 | 0.002 / 0.002 | 0.516 / 0.517 | 0.375 / 0.625 | **0.763 / 0.792** |
| SmokeRoom fold A | 0.627 / 0.898 | 0.797 / 0.803 | 0.820 / 0.820 | **0.882 / 0.906** |

Inside dense smoke, the share of frame pairs (k, k+3) with at least 30 verified inliers is 0% for SuperPoint,
18–21% for ALIKED and 77–86% for FogFeat. With FogFeat as the evidence the full trajectories are the same as the
training-free version above. See [`verify_repair/report/REPORT.pdf`](verify_repair/report/REPORT.pdf).

### Mid-evaluation: defogging (DROID-SLAM, ATE RMSE in m, median of 3 runs)

| MOR | EOW foggy | EOW base | EOW fine-tuned | MF foggy | MF base | MF fine-tuned |
|---|---:|---:|---:|---:|---:|---:|
| 50 m | 0.056 | 0.043 | 0.045 | 3.98 | 6.75 | 5.15 |
| 75 m | 0.055 | 0.053 | 0.041 | 6.02 | 6.81 | 6.63 |
| 100 m | 0.047 | 0.057 | 0.045 | 4.97 | 4.23 | 6.49 |
| 150 m | 0.047 | 0.043 | 0.043 | 4.52 | 4.59 | 6.60 |
| Clean | 0.043 | | | 3.76 | | |

Fine-tuning raises MF PSNR well above the foggy input, yet MF trajectories get worse at every fog level. On EOW the differences are millimetres. In 12 of 13 MF conditions the three runs gave identical trajectories, so these numbers have no run-to-run spread yet. ORB-SLAM3 and Rover-SLAM were not run on this fog data; they are part of the final benchmark in `verify_repair/`.

## External dependencies

| Dependency | Version used | Role |
|---|---|---|
| [DROID-SLAM](https://github.com/princeton-vl/DROID-SLAM) | commit `2dfd39f`, unmodified | Learned dense SLAM |
| [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3) | commit `4452a3c`, export-only patch | Feature-based baseline (final stage) |
| [Rover-SLAM](https://github.com/zzzzxxxx111/Rover-SLAM) | commit `452a37a`, export-only patch | Learned-feature baseline (final stage) |
| [LightGlue](https://github.com/cvg/LightGlue) | pip | SuperPoint / ALIKED / FogFeat matching (final stage) |
| [evo](https://github.com/MichaelGrupp/evo) | pip | Trajectory evaluation |

Exact commits and patches for the final stage: `verify_repair/third_party/`.

Data:
- Mid-evaluation: TartanAir Endofworld and SubT-MRS Multi_Floor, both with ground-truth poses.
- Final stage: SubT-MRS SmokeRoom (real smoke, test only); FogFeat is trained on clean frames of seven other
  SubT-MRS sequences (listed in `verify_repair/README.md`).

## Running

### Mid-evaluation (defogging)

The scripts were written for a SLURM cluster with 4 GPUs per node. Paths such as `/scratch/Ananya_Kulkarni/...` and the conda env `visia` are hard-coded at the top of each script and need changing elsewhere.

```bash
# 1. Defogging (needs the private DriveDefog codebase)
sbatch defogging/run_drivedefog_6mor.sh                     # base model
sbatch defogging/run_ft_eow_mf_all.sh                       # fine-tune + defogged EOW/MF frames

# 2. SLAM
bash   slam/droid/install_droid.sh                          # then install_droid2.sh if lietorch fails
python slam/droid/run_droid_all.py                          # 78 runs, about 40 min on 4 GPUs
python slam/droid/summarize_droid.py                        # -> droid_runs.csv, droid_summary.csv
```

Single clip example:

```bash
python slam/droid/droid_clip.py --images <frame folder> --domain multifloor --out <out dir> \
    [--frames-from <folder whose frame numbers to use>]
```

### Final stage (verify-and-repair, FogFeat)

See [`verify_repair/README.md`](verify_repair/README.md) for setup (baseline commits and patches, datasets,
checkpoint). In short:

```bash
python verify_repair/scripts/download_fogfeat.py          # -> verify_repair/scatterfeat/runs/fs_vhs_s0/last.pt
cd verify_repair/fair_benchmark
python droid_runner.py --seq SmokeRoom_s2 --out results/SmokeRoom_s2/droid/run_01
./fs_seq.sh SmokeRoom_s2 fs_vhs_s0                          # FogFeat caches + verify-and-repair
python evaluate.py --seq SmokeRoom_s2                       # success-AUC
```
