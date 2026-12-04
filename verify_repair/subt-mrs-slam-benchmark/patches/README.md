# Optional sparse-map export patches

The custom C++ wrappers accept `--map-points output.xyz`. This option requires `System::GetAllMapPoints()`, which is not public in standard upstream trees.

Apply the matching patch from the upstream repository root:

```bash
git apply /path/to/subt-mrs-slam-benchmark/patches/orb_slam3_map_export.patch
# or
git apply /path/to/subt-mrs-slam-benchmark/patches/rover_slam_map_export.patch
```

Then install the matching wrapper and rebuild. The normal benchmark does not require these patches; they are only for map-point visualization.
