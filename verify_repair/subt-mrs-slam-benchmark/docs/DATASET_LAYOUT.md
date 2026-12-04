# Dataset layout

Set `SUBT_MRS_DATA_ROOT` to a directory that contains one folder per sequence:

```text
data/
  Multi_Floor/
  Long_Corridor/
  BlockLiDAR/
  BlockVisual/
  SmokeRoom/
  OutdoorNight/
  FlashLight/
  Endofworld/
```

Each folder must retain the original SubT-MRS hierarchy below `data/`, including the RGB image directory, `timestamps.txt`, and `calibration/intrinsics.yaml` plus `calibration/extrinsics.yaml`.

The runners discover `cam_0/timestamps.txt` for SubT-MRS sequences and `image_lcam_front/timestamps.txt` for Endofworld. They validate timestamp monotonicity, image/calibration dimensions, and camera model before a run begins.

`BlockLiDAR` is handled specially: its archive contains more PNG entries than timestamps. The runner uses the complete timestamp-aligned prefix and records that fact in run metadata.
