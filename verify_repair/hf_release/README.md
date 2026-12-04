---
license: gpl-3.0
tags:
- keypoint-detection
- local-features
- slam
- smoke
- fog
library_name: pytorch
---

# FogFeat (fs_vhs_s0)

Code: https://github.com/ananya12k/FOG_GOD_MR (folder `verify_repair/`).

FogFeat is an ALIKED keypoint detector/descriptor distilled from clear views so that it keeps
firing on scene structure in smoke and fog. Its descriptors stay in the pretrained ALIKED space,
so the pretrained LightGlue (ALIKED) matcher is used unchanged.

- **Training data:** only clean frames from seven SubT-MRS sequences (Long_Corridor, Multi_Floor,
  BlockLiDAR, BlockVisual, FlashLight, OutdoorNight, Endofworld; 7,128 frames), with synthetic smoke
  rendered by our volumetric heterogeneous smoke model (VHS). No other dataset is used for training.
- **Test data never seen in training:** SubT-MRS SmokeRoom (real smoke).
- **Teacher:** frozen pretrained ALIKED on the clear frame. **Init:** pretrained ALIKED.
- Training arguments: `args.json`; training log: `train_log.txt`.

## Files
- `last.pt` — PyTorch `state_dict` of the student ALIKED.

## Use
Place the file at `scatterfeat/runs/fs_vhs_s0/last.pt` in the code repository
(or run `python scripts/download_fogfeat.py`), then build match caches with

```bash
python fair_benchmark/tri_matches.py --seq <SEQ> --featw=fs_vhs_s0
```

## Results (SmokeRoom, frame k vs k+3, share of pairs with >= 30 verified inliers inside the smoke)
| detector + LightGlue | s2 | s1 |
|---|---|---|
| SuperPoint (pretrained) | 0% | 0% |
| ALIKED (pretrained) | 18% | 21% |
| FogFeat | 77% | 86% |
