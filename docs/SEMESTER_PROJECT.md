# Reverse Cinematography
## When do catchlights help recover the direction of a light?

The camera lens and the reflecting outer surface of the cornea form a catadioptric imaging system. Fit the visible limbus as the image of a circular boundary, recover the position and orientation of an ellipsoidal cornea, and back-trace each camera ray using the surface normal at its intersection. Recover directions and their observed support from native eye pixels. The present pipeline implements this geometric core, with a weak-perspective limbus pose fit and a camera-facing hemisphere for evaluation. The project tests when these rays tell us where the light is and when a portrait estimator should trust them. [Corneal imaging paper](https://cave.cs.columbia.edu/Statics/publications/pdfs/Nishino_IJCV06.pdf) · [Ray tracing implementation](../reverse_cinematography/optics.py)

## Evidence available now

The public controlled-light study now uses the full cropped Yale B archive, all ten USC Light Stage 1 and 2 demo archives, and the staged POLAR preview. The Yale experiment has both an automatic run and a reference-image-reviewed run on held-out people. The light-stage archives serve different measurements according to their available calibration. [Expanded experiments](PUBLIC_LIGHT_STAGE.md) · [20-minute talk and demo](TALK_20_MIN.md)

### Eye-signal ablation on measured portraits

The existing experiment screened 150 SPLiT portraits and retained 99 under the same fit and inference criteria. It held out provisional scene groups in three folds and used three seeds. The new experiment adds 18 matched training runs using the original maps, folds, initialization, optimizer and validation selection. The shuffled condition permutes RGB triplets within each portrait’s valid cells, preserving the support and colors while disrupting their arrangement. The support condition sets RGB to zero. The aligned condition uses the original corneal map.

| Input to the residual head | Dominant direction error ↓ | Relative RGB map loss ↓ | Energy-weighted lobe recall ↑ | Pooled precision ↑ |
|---|---:|---:|---:|---:|
| Face only | 25.435° | 0.3211 | 28.88% | 31.10% |
| Face + eye support | 25.481° | 0.3232 | 28.86% | 31.38% |
| Face + shuffled eye RGB and support | 25.449° | 0.3195 | 29.00% | 31.22% |
| Face + aligned eye RGB and support | 25.531° | 0.3175 | 28.70% | 31.09% |

Direction and map loss use 99 portraits. Recall and precision use 78 portraits with multiple HDR brightness lobes. Scores average seeds within each portrait first, except precision, which pools detections across seeds and portraits. Equal weighting of the nine scene groups gives the same direction and map-loss conclusions. Aligned RGB yielded the lowest mean map loss, and shuffled RGB retained part of that reduction. Both map-loss differences changed sign across seeds. Direction and lobe recall changed little. The shuffle disrupts iris texture as well as reflection location, so this comparison tests the value of the observed spatial arrangement, with limited attribution to the reflections themselves.

The reference alignment uses approximate crop intrinsics and panorama registration. The release provides 19 byte-distinct reference panoramas for the full 150 portraits, and subject overlap across provisional scene groups is unknown. Treat these as exploratory scene-grouped results, and show group effects and seed spread in the paper. [Original measured study](../work/real-data-pilot/split-only-experiment/REPORT.md) · [Ablation scores and group breakdown](../work/semester-project/cornea-ablation/summary.json)

### How often did the cornea see the brightest reference direction?

Of 99 eligible portraits, 66 had two passing eye fits. The reference peak fell in the selected eye's mapped support in 34 cases and in the union of both eyes' support in 38. Median coverage increased from 33.6% to 44.5% of the front hemisphere. Even in the 34 cases with the reference peak in the selected eye's support, directly interpreting the brightest lobe of the projected RGB as the key gave a mean error of 35.9°. The mean was 65.7° when the peak fell outside support. Available directions and the identification of a reliable reflection are separate bottlenecks. These counts use the study's nominal panorama registration. [Two-eye support audit](../work/semester-project/split-cornea-observability.json)

### Catchlight recovery under resolution loss

The staged POLAR preview has seven captures at 0° elevation and rig azimuths from −54° to +54°. The native glint moved monotonically by about 79 pixels in both eyes. Area averaging the same crops and keeping the original fixed detector recovered **14/14** locations at native and half linear resolution, **8/14** at quarter resolution, and **0/14** at one-eighth resolution. Recovery means within six native pixels of the visually checked native centroid. Every miss fell below the detector’s brightness threshold. This measures one capture and one detector’s sensitivity to resolution. The two eyes share the same capture, and the preview lacks the camera registration required for absolute direction error. [POLAR project](https://rex0191.github.io/POLAR/) · [Native sweep and review](../work/polar-pilot/glint-check/README.md) · [Resolution results](../work/semester-project/polar-resolution/summary.json)

## Study with SPLiT

The initial confidence-gated implementation has completed the three held-out folds. It used eye evidence in 22 of 150 portraits and changed mean error from 26.39° to 26.34°. [Gated fusion results and public OLAT fallback](GLINT_FUSION.md)

Build a sparse light estimate from catchlights. Detect locally bright candidates inside the visible corneal mask. Project each centroid directly to a ray for scoring, and retain the dense projected RGB and support for inspection. Estimate angular uncertainty by perturbing the centroid and limbus fit under image-only rules. When both eyes have candidates consistent with the same sufficiently distant source, use their directional agreement as additional evidence. Use a simple validation-selected rule to apply the eye correction or fall back to the guarded face-only SPLiT estimate.

Compare the guard with face only, direct projected RGB, and the existing fixed blend on the same scene-grouped folds. Include a simpler frontal-mirror projection from the same highlights and the aligned, shuffled, and mask-only eye evidence as controls. Freeze thresholds on development scenes and compare full-cohort dominant error, accepted-case error on the same portraits, and fraction accepted. Reference support is a diagnostic label and cannot enter the gate. Measure source-lobe precision as well as recall. The practical contribution is a coverage and failure analysis of corneal sensing on ordinary portraits, under the available scene registration. [SPLiT paper and release](https://costrice.github.io/split/)

## Native-resolution optics and calibrated lamps

EyeNeRF supplies the native-resolution experiment. The current run uses 42 eyes across six public capture sequences, with a controlled four-level resolution sweep and more than 1.39 million original RGB samples traced through the cornea. BecomingLit supplies the primary absolute-angle benchmark after the authors grant access. Its camera matrices and metric lamp positions let us score a ray against the direction from the actual reflection point to the active LED. Estimate pose from the bracketing fully lit frames and report coverage, motion exclusions and error on reserved lamps. Keep the personal calibration condition separate from the condition using tracking frames alone. [Native experiment and commands](CORNEAL_CALIBRATION.md)

Put the physical estimate beside the full-portrait, raw-eye, native-ray and combined conditions as labeled captures become available. Start with the same visible eye pixels and matched capacity for the raw and ray inputs. Keep POLAR as a lower-resolution comparison with nominal rig registration. [POLAR protocol and model commands](POLAR_STUDY.md)

## Finish the project in seven days

| Day | What should be complete |
|---|---|
| 1 | Freeze the catadioptric protocol and SPLiT baseline. Stage EyeNeRF and request BecomingLit access. |
| 2 | Verify native ray directions and the resolution sweep on EyeNeRF. Run BecomingLit intake on an authorized first take when available. |
| 3 | Freeze the correction rule on SPLiT development scenes. Qualify motion and glint detection on the first calibrated BecomingLit take. |
| 4 | Score SPLiT on held-out scenes and compare against the face-only and fixed-blend baselines. Run the direct known-light optical benchmark if calibration passed. |
| 5 | Break down direction error by source support, fit uncertainty, and resolution. Use the raw-eye models and a matched geometry-input model as controls where data are ready. |
| 6 | Assemble the paper and figures. Show a native limbus fit, observed glint and traced ray next to a failure for the demo. |
| 7 | Reproduce the scored results and verify figures against raw data. If BecomingLit approval is pending, present the EyeNeRF resolution experiment and the POLAR and Yale controls with their calibration limits. |

Use angular direction error as the primary endpoint. Report map loss, lobe recall and precision with their denominators for the separate measured analysis. The one-week submission is an approximately six-page paper, code and protocols, two core figures, and a short live or recorded demo. [Longer protocol](../PROJECT_PLAN.md) · [Film intake and prior readings](../work/film-stills/README.md)

## Reproduce the completed extensions

Run from the repository root with the staged private workspace. Use the original experiment’s CUDA device type and PyTorch version for the matched ablation. The prepared cohort and original checkpoints must already exist. The POLAR resolution check runs on CPU and needs the seven native JPEGs and their reviewed pilot centroids.

```bash
pilot=work/real-data-pilot
py="$pilot/env/bin/python"
"$py" -m scripts.cornea_ablation \
  "$pilot/split-only-experiment" work/semester-project/cornea-ablation
PYTHONPATH="$PWD:$PWD/$pilot" "$py" -m scripts.split_cornea_observability \
  work/semester-project/split-cornea-observability.json
"$py" -m scripts.polar_glint_resolution \
  work/polar-pilot/027/01/C11 work/polar-pilot/glint-check \
  work/semester-project/polar-resolution
"$py" -m pytest tests -q
```

![Paired corneal ablation by evaluation setting](../work/semester-project/cornea-ablation/ablation.png)

![POLAR catchlight recovery by downsampled eye crop width](../work/semester-project/polar-resolution/resolution.png)
