# Trust-gated visual SLAM for smoke and fog (SubT-MRS)

**ScatterPoint features + trust-gated matching and mapping, on Rover-SLAM**

## 1. Problem

Feature-based monocular SLAM fails in smoke and fog. Scattering forms the image as

    I = g(x)·J(x) + o(x) + noise,   g = k·t,   o = k·A·(1−t) + b,   t = exp(−β(x)·depth)

where k and b are the camera's exposure gain and offset. This has three effects:

- **Contrast loss** that grows with depth.
- **Noise amplified** by auto-exposure gain.
- **View-inconsistent appearance.** Drifting smoke changes β between frames, and smoke wisps and
  light glow create texture that belongs to the medium, not the scene.

## 2. What the fair benchmark revealed (SmokeRoom, identical inputs, 3 runs, failures counted)

| finding | evidence |
|---|---|
| DROID-SLAM never "loses" tracking but its trajectory is destroyed by smoke | 100% completeness, success-AUC ≈ 0.00 (robust or LSQ alignment) |
| ORB-SLAM3 is accurate until smoke, then lost for the rest of the run | 55% completeness, 0% in dense smoke |
| Rover-SLAM (SuperPoint + LightGlue) is the best baseline | robust success-AUC 0.625 |
| No baseline passes a single 10 s window in dense smoke | 0% at both 12 Hz and 24.5 Hz |
| **More robust features alone make SLAM worse** | DHS fine-tune: dense-smoke completeness 6% → 42%, but success-AUC 0.63 → 0.45 |
| The cause is match **precision** | SIN doubles correct matches in dense smoke but triples wrong ones (precision 0.62 → 0.38) |

**Conclusion.** In smoke the decisive quantity is not *how many* matches a front-end produces,
but whether the SLAM system can tell **which matches and which frames to trust**.

## 3. Method

### 3.1 ScatterPoint front-end (SuperPoint/LightGlue-compatible, exported to the Rover ONNX interface)

1. **SIN: Scattering-Invariant Normalisation (closed form, in-network).** Under the formation model
   with g and o smooth at scale σ, z = (I − μ_σ)/(s_σ + k·σ_n) is invariant to (g, o). The floor
   k·σ_n, a robust MAD estimate of sensor noise, prevents noise amplification where the medium has
   erased the signal. There is no learned estimator, so there is no synthetic-to-real gap.
   *Ablation:* a learned scattering-inversion stem (v2/v3) was worse on real smoke and was rejected.
2. **DHS training (Differential Heterogeneous Scattering).** Each view of a homography pair gets an
   independent log-normal β-field, airlight, glow, Poisson–Gaussian noise and auto-exposure. Depth
   comes from Depth-Anything-V2. The network is trained by:
   - visibility-weighted distillation from a clear-image SuperPoint teacher;
   - cross-fog InfoNCE between the two differently fogged views.

   Training uses clear SubT-MRS sequences only.
3. **Scene-consistency trust head.** A per-keypoint probability that the detection belongs to rigid
   scene structure rather than to the medium (smoke texture, glow, noise). It is trained in two
   stages:
   - **Synthetic.** Positives are the student's fogged-image detections that coincide (≤ 4 px)
     with a clear-image teacher keypoint at visible depth. Everything else is a negative, including
     detections on the view-inconsistent smoke texture.
   - **Real geometric adaptation (optional).** On the SmokeRoom *train fold* only (frames ≥ 7200), a
     LightGlue match is a positive if it lies < 2 px from the GT epipolar line and a negative if it is
     off by > 4 px. Only the trust head is updated; descriptors stay frozen, so the model stays in
     SuperPoint space.

### 3.2 Trust-gated SLAM (Rover-SLAM back-end, `Rover-SLAM-TG`)

The exported keypoint score is the trust. It is used at three levels:

1. **Trust-gated matching.** Keypoints with trust < τ_m never enter LightGlue.
2. **Trust-weighted optimisation.** Reprojection information in pose optimisation and in local BA
   is scaled by trust, so untrusted observations pull less.
3. **Visibility-aware mapping.**
   - A frame with too few trusted keypoints is tracked against the existing map but cannot
     become a keyframe.
   - Map points are only triangulated from trusted observations.

   Smoke cannot corrupt the map built in clear air, and relocalisation after the smoke lands on an
   intact map.

### 3.3 Novelty

- A closed-form scattering + exposure invariant built *into* a keypoint network, with a
  physically derived noise floor.
- Training on **view-inconsistent** heterogeneous scattering, with visibility-weighted
  distillation.
- A **scene-consistency trust** signal learned physically (synthetic) and geometrically (real
  epipolar consistency), propagated end to end into SLAM: matching, optimisation weights, and
  keyframe and map-point creation.
- Diagnosis backed by a fair benchmark: in smoke, recall-oriented robustness hurts SLAM, and
  precision is what counts.

## 4. Test sets (SubT-MRS only)

| set | frames | used for | models that may be scored |
|---|---|---|---|
| T1 SmokeRoom full | 2772–9656 (moving window) | real smoke + haze, zero-shot | baselines and synthetic-only models |
| T1-A SmokeRoom held-out fold | 2772–7199 | clear → haze → dense smoke | all models, including real-adapted ones (adapted on ≥ 7200 only) |
| T2 controlled fog | clear SubT-MRS GT sequence + homogeneous fog, 3 densities | fog as a controlled variable | all (flagged synthetic) |

Visibility classes come from dark-channel transmission (< 0.43 = haze/smoke) and gradient energy
(< 0.02 = dense smoke).

## 5. Results

See `RESULTS.md` (generated from `fair_benchmark/results/*/per_run.csv` and
`scatterfeat/eval/summary_*.csv`).
