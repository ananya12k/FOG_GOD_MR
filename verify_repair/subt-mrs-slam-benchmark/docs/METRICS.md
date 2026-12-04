# Metrics and interpretation

Each completed run writes `metrics.json`, `frame_stats.csv`, `feature_stats.csv`, `mapping_stats.csv`, `events.csv`, final and online trajectories, configuration, manifest, metadata, console log, and per-run plots.

- **ATE RMSE**: Sim(3)-aligned absolute trajectory error in metres after timestamp association. It is absent when no independent usable ground-truth path exists.
- **RPE**: consecutive, one-second, and where possible ten-metre relative pose errors evaluated only inside continuous tracked segments.
- **Tracking coverage**: ORB/Rover native successful tracking frames divided by processed frames. DROID uses finite final pose availability; it has no directly comparable native lost-tracking state.
- **Processing FPS**: processed frames divided by measured tracking time. DROID stride must be reported because it can process a subsampled stream.

Do not interpret low ATE on a small retained segment as full-video robustness. Always report tracking coverage beside ATE.
