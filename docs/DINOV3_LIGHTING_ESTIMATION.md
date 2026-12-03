# Lighting estimation with corneal rays and portrait pixels

These are controlled direction-estimation probes. The original paper settings, data requirements, and locally verified assets are documented in the [reproduction audit](PAPER_REPRODUCTION.md).

The target is the unit direction from the face toward a single measured lamp. The same study also tests estimating the declared disk center of an added synthetic fill light. An HDR panorama needs radiance labels and additional evaluation. Keep that benchmark separate from the angular direction task.

## Recent lighting-estimation papers

| Route | Evidence and what we implemented |
|---|---|
| **Frozen features with a trained head** | The November 2026 LightMatch preprint compares five frozen backbones and uses DINOv3 patch tokens, eight learned queries and two attention blocks to regress spherical harmonics of portrait illumination. It trains its head on rendered faces and real OLAT composites. We use the same query structure on ViT-S/16, cache the patch tokens, and train a directional output using the available lamp labels. The DINOv3 weights come from the pinned timm release. [LightMatch, §4 and §6](https://arxiv.org/html/2611.22005v1) · [DINOv3 paper](https://arxiv.org/abs/2508.10104) · [Checkpoint](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m/tree/3bf4720a82ec2066db88137180ff1f83a675cef0) |
| **Supervised lighting model from scratch** | SPLiT trains with known render lighting and represents specular source structure and diffuse/context evidence separately. Recent ASG Lighting (IEEE TIP, 2025) predicts directional lobe parameters with a supervised transformer stage. VENI (CVPR 2026) demonstrates that token directions matter in transformer designs for spherical illumination, using explicit coordinates and a learned spherical prior. Our controlled scratch model starts the entire ViT-S/16 and the attention head from random weights. It predicts a distribution over near-uniform spherical directions in one forward pass. It tests whether explicit supervision and geometry can replace transfer for this target. [SPLiT](https://costrice.github.io/pdfs/split.pdf) · [ASG Lighting](https://ieeexplore.ieee.org/abstract/document/11028879) · [VENI](https://openaccess.thecvf.com/content/CVPR2026/papers/Walker_VENI_Variational_Encoder_for_Natural_Illumination_CVPR_2026_paper.pdf) |
| **Modern full-HDR reference** | LuxDiT (NeurIPS 2025) fine-tunes a video diffusion transformer on synthetic lighting. Lighting in Motion (CVPR 2026) predicts a mirror and diffuse sphere at multiple exposures, then recovers a common HDR map with differentiable rendering. UniLight (CVPR 2026) aligns different observations and adds directional supervision through spherical harmonics. These are useful designs for the eventual HDR task. Their outputs and supervision differ from a labeled lamp direction. [LuxDiT](https://papers.nips.cc/paper_files/paper/2025/hash/07b02efbb28aeb2d339d2b7c80f0adb3-Abstract-Conference.html) · [Lighting in Motion](https://openaccess.thecvf.com/content/CVPR2026/papers/Bolduc_Lighting_in_Motion_Spatiotemporal_HDR_Lighting_Estimation_CVPR_2026_paper.pdf) · [UniLight](https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_UniLight_A_Unified_Representation_for_Lighting_CVPR_2026_paper.html) |

## The three inputs

| Input | Pixels and features the estimator sees |
|---|---|
| **Corneal rays only** | Both eyes, using the native samples already back-traced from the camera to an ellipsoid surface and reflected into azimuth and elevation bins. Each map retains intensity, positive local contrast, and validity as channels. The views occupy fixed left and right tiles. The model sees no face frame. |
| **Full portrait only** | Every pixel in the released image, including its eyes and background, square-padded after orientation and reduced to 128×128. For Yale this is the complete distributed cropped image. For POLAR it is the entire released C11 JPEG before our face/eye crop. |
| **Both combined** | The same full image and the same ray tiles, encoded by a shared ViT. The head attends to both sets of patch tokens, with separate modality embeddings and learned patch positions. Any improvement measures the value of adding explicit ray evidence over the unmasked full-frame baseline. |

The head projects 384-D ViT tokens to 128 dimensions. Eight learned queries attend to the spatial tokens in two cross-attention, self-attention and MLP blocks. The output assigns probability to 256 Fibonacci-sphere directions. We use a soft label centered on the true lamp, cross-entropy, and a cosine loss on the normalized probability-weighted direction. The same head and representations are used in both training regimes. AdamW uses a one-epoch warmup and cosine decay with peak learning rates of 0.0003 for the frozen head and 0.0005 for scratch. Training runs up to ten epochs with batches of 80 portraits, and held-out validation selects checkpoints by mean angular error. The frozen run caches patch features once and optimizes only the head. The scratch run updates the ViT and head together.

The primary comparison uses 2,310 Yale and 6,109 POLAR frames. The test splits preserve the earlier identity holdouts and directional-sector holdouts. POLAR also holds out one expression. We report person-balanced angular error and accuracy within 15°, averaging across two seeds. The public POLAR sample has three test people and approximate rig registration. The Yale unseen-lamp validation band contains 12 frames. The optical projection assumes approximate intrinsics and an initial frontal corneal axis.

## Measured direction errors

| Training and input | Yale new people | Yale new people and lamps | POLAR new people | POLAR new people and lamps | POLAR new people and expression |
|---|---:|---:|---:|---:|---:|
| Frozen DINOv3, corneal rays | 55.17° | 52.50° | 68.25° | 66.30° | 81.93° |
| Frozen DINOv3, full portrait | **8.22°** | **11.79°** | 8.75° | **11.58°** | **10.35°** |
| Frozen DINOv3, combined | 8.65° | 12.55° | **8.69°** | 11.87° | 10.59° |
| From scratch, corneal rays | 59.33° | 53.26° | 52.42° | 106.61° | 83.47° |
| From scratch, full portrait | 9.81° | 23.45° | 15.53° | 27.99° | 28.48° |
| From scratch, combined | 11.39° | 17.33° | 15.40° | 24.40° | 27.23° |

The frozen full-image model led in four of the five settings. The fifth differed by 0.06° and the paired interval spanned zero. Adding rays reduced scratch error on held-out lamps by **6.12° on Yale** and **3.59° on POLAR** on average. The direction of the change varied across the two paired seeds, including a large difference in the scratch full-image errors. The paired improvements across people describe this test and do not capture seed uncertainty. The corneal model alone had high angular error and approached the constant training-direction prior on Yale. These numbers measure learned prediction on all held-out frames. The separate optical glint experiment measured relative directional changes when glints could be isolated. [Yale scores](../work/semester-project/yale-dinov3-report/summary.json) · [POLAR scores](../work/semester-project/polar-dinov3-report/summary.json) · [Optical experiment](PUBLIC_LIGHT_STAGE.md)

The held-out-lamp controls keep the same full portrait and a second eye input. They compare the same native iris samples in raw coordinates, ordered ray coordinates and ray maps with the intensity and contrast locations shuffled. Scratch traced rays beat raw coordinates on both cohorts. Shuffling the ray values preserved the gain and edged out ordered rays on both. This tests the role of directional ordering separately from having the extra pixels and validity mask. [Matched eye controls](../work/semester-project/dinov3-eye-representation-controls.json)

## Larger backbone on the RTX 4090

ViT-L/16 has 303 million backbone parameters and 1,024 features per token. The size comparison keeps the 128-pixel input, two seeds, validation selection, query head width and held-out scenes fixed. The frozen run caches ViT-L patches in half precision. A separate random-init ViT-L run probes the two new-lamp settings with one seed, the same effective batch of 80, and microbatches of 16 to fit full-network backpropagation on the 24 GB card. [ViT-L checkpoint](https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m/tree/30c1109559f65dea34316b0d4842d35c5771fe11)

| Frozen ViT-L/16 input | Yale new people | Yale new people and lamps | POLAR new people | POLAR new people and lamps | POLAR new people and expression |
|---|---:|---:|---:|---:|---:|
| Corneal rays | 52.56° | 53.13° | 63.78° | 65.82° | 70.91° |
| Full portrait | 9.15° | 14.48° | 8.62° | 14.19° | 13.38° |
| Both combined | 9.56° | 17.04° | 8.90° | 14.59° | 14.39° |

The larger frozen model improved full-photo error by 0.13° on POLAR's familiar-lamp setting. The smaller frozen model had lower full-photo error in the other four settings. This comparison controls input resolution and training budget. It leaves open whether more native photo pixels, more independent training people or a longer head fit changes which size works best. [Yale scaling report](../work/semester-project/yale-dinov3-scale-report/summary.json) · [POLAR scaling report](../work/semester-project/polar-dinov3-scale-report/summary.json)

| Random-init ViT-L/16 on new people and lamps | Corneal rays | Full portrait | Both combined |
|---|---:|---:|---:|
| Yale | 53.41° | **14.05°** | 28.32° |
| POLAR | 107.11° | **24.42°** | 31.57° |

The large scratch model improved the full-photo direction estimate on both lamp holdouts relative to the smaller scratch model. Adding rays made the large scratch model worse in both cases. This exploratory scaling check has one seed. The same-seed full-only small comparison was 16.44° for Yale and 32.39° for POLAR.

## LightYourFace

The ICML 2026 release contains 165,419 rendered facial fill-light components and labels for the source disk. The training archive does not include the original FFHQ photos. The separate edited validation release has 1,002 complete edited source photos and 3,006 light components. It lets us test the label signal with all captured pixels and the original lighting still present. We follow the authors' sRGB mixture with fixed coefficients, 0.3 for the edited source and 0.6 for the added component. The target is the direction toward the added disk, calculated from its offsets and plane distance in renderer coordinates. We keep every variant of each source photograph in one partition. Synthetic optical fidelity is unverified, so this data is used for the photo branch. Actual corneal inputs come from measured Yale and POLAR. [Light Up Your Face, ICML 2026](https://proceedings.mlr.press/v306/gong26j.html) · [Release and mixture](https://huggingface.co/datasets/GOBUNU/LightYourFace-160K)

| Full-image regime | Isolated component | Edited portrait with added fill |
|---|---:|---:|
| Frozen DINOv3 ViT-S/16 | 7.88° | 10.46° |
| Frozen DINOv3 ViT-L/16 | **7.02°** | **8.76°** |
| From scratch | 9.75° | 13.28° |

The pilot uses the same 369 test renders from 123 held-out photos on both sides and one seed. These scores measure a controlled change from isolated rendering to estimating the added source in a photo. I verified the published archive SHA-256 and staged all 165,419 components, from 65,408 source photos. The source-disjoint split includes 132,048 train, 16,710 validation and 16,661 test components. Full-archive runs consume isolated components since the full release references external source photos. [Isolated pilot](../work/semester-project/light-your-face/dinov3-pilot/synthetic-source-holdout/test.json) · [Composite pilot](../work/semester-project/light-your-face/dinov3-composite-pilot/synthetic-source-holdout/test.json) · [Full archive provenance](../work/semester-project/light-your-face/train-data/provenance.json)

| Full synthetic archive model | Mean direction error | Within 15° |
|---|---:|---:|
| Frozen DINOv3 ViT-S/16 | 5.81° | 96.7% |
| ViT-S/16 from scratch | 6.04° | 95.5% |
| Frozen DINOv3 ViT-L/16 | **5.08°** | **98.3%** |

These one-seed results evaluate 16,661 renders from 6,605 held-out source photos after four epochs. The full-scale scratch and frozen ViT-S fit the same spherical task under the same data budget. ViT-L improved the frozen head by 0.73° on this synthetic test. The original-photo-plus-fill comparison above still uses the smaller edited release. [Audited full-archive scores](../work/semester-project/light-your-face/dinov3-full-results.json)

I then initialized the two real-data models from their corresponding composite checkpoints and repeated the three inputs on the same held-out people. For full portraits, composite training changed the frozen DINOv3 result from 8.22° to 8.51° on Yale and from 8.75° to 8.48° on POLAR. For the combined scratch model it changed 11.39° to 10.31° on Yale and 15.40° to 16.61° on POLAR. These paired transfers show that added synthetic supervision can help a particular cohort and input while losing ground on another. This experiment transfers the checkpoint selected in the synthetic pilot and then fits on real training people. It has one synthetic initialization per regime and two real-data seeds. [Measured transfer summary](../work/semester-project/dinov3-composite-transfer-summary.json)

## Full RGB composites and transfer to measured captures

The 165,419 released fill components are joined to their numbered FFHQ source photographs. The input is the entire released aligned portrait in RGB at 128 × 128. The source file is NVIDIA’s FFHQ-r07 TFRecord, verified against NVIDIA’s published checksum. Ten records distributed across the file match the corresponding original 1024 × 1024 PNGs after box downsampling, pixel for pixel. The study fixes the source multiplier at 0.3 and adds 0.6 times the fill component in sRGB. For transfer, the rendered disk’s horizontal and vertical offsets are sign-flipped into the benchmark’s image-right and up convention. The signs were inferred from the displacement of the rendered contribution across 8,000 same-source pairs drawn exclusively from training. [FFHQ release](https://github.com/NVlabs/ffhq-dataset) · [LightYourFace mixture](https://huggingface.co/datasets/GOBUNU/LightYourFace-160K) · [FFHQ ID audit](../work/semester-project/full-scale/ffhq/id-audit.json) · [Axis audit](../work/semester-project/full-scale/synthetic-axis-audit.json)

The matched comparison uses the ViT-S/16 architecture and the same directional prediction head. The largest split contains 132,048 training composites across 52,207 source photographs. The nested smaller splits train on 13,192 composites from 5,221 photos and 39,569 composites from 15,662 photos. All budgets validate on 16,710 composites and test on 16,661 composites from 6,605 held-out source photos. Each training budget runs 20 epochs, so larger subsets also receive more optimizer steps. The full matched comparison uses two seeds. The smaller budgets and the frozen ViT-L/16 capacity check use seed 0. The measured transfer setup initializes the full and combined variants from the corresponding full RGB checkpoints, then fits on measured Yale and POLAR training subjects using their established splits. The eye-only condition trains directly on measured pixels. [Run commands](../work/semester-project/full-scale/run.sh)

| Training photographs | Frozen DINOv3 ViT-S error | Random-init ViT-S error | Frozen within 15° | Random-init within 15° |
|---:|---:|---:|---:|---:|
| 5,221 | 10.42° | 9.69° | 81.77% | 84.26% |
| 15,662 | 8.69° | 7.97° | 87.83% | 89.74% |
| 52,207 | 7.56° | 6.68° | 91.40% | 93.71% |

The one-seed frozen ViT-L reaches 6.96° and 93.43% within 15° on the same FFHQ test. On the separately edited CelebA validation release, scored as an external test of the full-data checkpoints, mean error is 8.33° for the frozen ViT-S, 11.13° for the randomly initialized ViT-S, and 7.43° for the frozen ViT-L. The external test uses 3,006 composites from 1,002 source portraits with edited original illumination. [Learning curves](../work/semester-project/full-scale/report/learning-curves.png) · [Edited validation scores](../work/semester-project/full-scale/report/edited-validation.json)

On measured lamps, full RGB composite training reduced the whole-photo error in all five settings for both training regimes. The primary hard settings below hold out both subjects and lamp directions. The direct comparison of ray order uses the same transfer checkpoints, held-out photos, and two seeds. [Full scores, per-seed results and paired intervals](../work/semester-project/full-scale/report/summary.json)

| Cohort and regime | Full portrait, measured training only | Full portrait after composite training | Full + traced rays | Full + raw iris | Full + shuffled rays |
|---|---:|---:|---:|---:|---:|
| Yale, frozen DINOv3 | 11.79° | 9.86° | 9.40° | 9.60° | 9.43° |
| Yale, random init | 23.45° | 12.81° | 12.60° | 12.86° | 12.71° |
| POLAR, frozen DINOv3 | 11.58° | 10.64° | 10.23° | 10.58° | 10.19° |
| POLAR, random init | 27.99° | 17.35° | 17.68° | 17.31° | 17.75° |

Yale has eight held-out people and 125 portraits in this setting. POLAR has three held-out people and 480 portraits. Traced rays reduced frozen-head error by 0.45° on Yale and 0.41° on POLAR, with six of eight and three of three people improving. The difference between traced and shuffled maps was at most 0.11° across the four model and cohort comparisons. The results support auxiliary eye-region information in some conditions, while the control gives little evidence that its directional ordering produced the improvement. [Corneal controls](../work/semester-project/full-scale/report/corneal-controls.png)

### Ambient-light test from measured POLAR captures

Use the ten neutral C12 subjects and 149 measured light responses per subject. Project HDR environments onto the rig LEDs by solid-angle-weighted nearest-direction integration. Add one known LED and composite the measured responses in approximately linear RGB before tone encoding. Trace the two native eye regions with the same ellipsoidal cornea as the single-light experiment. Compare the traced rays alone, the whole image alone, and both together with raw-iris and shuffled-ray controls. Hold out people and panoramas together. The 7,680 training composites combine five people and 64 Poly Haven environments. Validation uses two people and 16 independent Poly Haven environments. The 1,440 test composites combine three people and 20 measured SPLiT environments. Lighting ratios and directions are known in the simulated rig. Camera registration and the linearization of the released JPEGs are approximate. Powered by Poly Haven. [Poly Haven assets](https://polyhaven.com/hdris) · [Ambient protocol and training](../work/semester-project/full-scale/ambient_study.py)

| Training | Full portrait | Corneal rays | Full + traced rays | Full + raw iris | Full + shuffled rays |
|---|---:|---:|---:|---:|---:|
| Frozen DINOv3 | 12.40° | 52.94° | 12.26° | 12.59° | 12.41° |
| Random init | 16.03° | 44.60° | 17.35° | 17.14° | 16.44° |

Both regimes ran for 20 epochs and two seeds for every input. The mean frozen-head change from adding traced rays was −0.15°, with a descriptive 95% interval of [−0.82°, +0.39°] when resampling people and environments. The random-init change was +1.32° [0.77°, 1.75°]. For the frozen model the change relative to shuffled rays was −0.15° [−0.92°, +0.45°]. Three test people limit the scope of the result. [Ambient scores and crossed bootstrap](../work/semester-project/full-scale/ambient/report.json) · [Environment manifest](../work/semester-project/full-scale/ambient/environments.json)

## Corneal calibration and the paired LightMatch benchmark

An independent forward construction of the ellipsoid and specular reflection checks the numerical backtrace on 432 corneal surface samples across three orientations. The old pipeline used a circular iris and pointed the corneal axis toward the camera. Nishino and Nayar estimate position and tilt from the projected limbus ellipse, start with a calibrated camera, and resolve the two possible gaze signs manually. This audit fits an ellipse to EllSeg boundary samples and initializes the gaze sign with the direction closest to the camera. The public JPEGs lack measured C12 intrinsics. The full-frame focal length remains an approximation, and the fitted camera-to-rig rotations can absorb systematic eye-pose errors. The learned atlases keep the shared front-facing ray support and average native samples within azimuth and elevation bins. [Nishino and Nayar, §2–4](https://cave.cs.columbia.edu/Statics/publications/pdfs/Nishino_IJCV06.pdf) · [Independent numerical test](../tests/test_cornea_optics.py)

| Optical model | Median of subject-level median errors |
|---|---:|
| Circular iris, frontal axis, nominal camera alignment | 15.02° |
| Circular iris and rotation fitted on other subjects | 12.79° |
| Limbus ellipse and approximate full-frame camera | 26.91° |
| Limbus ellipse and rotation fitted on other subjects | 10.25° |
| Limbus ellipse, rig rotation, and per-eye fit with known lamps | 5.93° |

The table uses the same 336 detected glints from ten C12 subjects, held out by both lamp and identity from each shared rotation fit. The last row uses a different subset of known lamps from each scored subject to calibrate their eyes. That setup has extra calibration measurements at inference. All five rows are conditional on detecting a glint and tracing it successfully. Shifting a detected position by one native pixel changes the inferred direction by about 4.8° at the median. The old eye input has a median native iris diameter of about 30 pixels and fills 691 of 2,304 ray bins per eye. In the earlier single-photo ambient test, always predicting the mean training direction scored 45.81° mean angular error against 52.94° for frozen cornea-only and 44.60° for random initialization. The old shuffle preserved the occupied bins and the global distribution of both channels. The full portrait also remained available in the fused control. [Glint audit](../work/semester-project/calibration-audit-replay/report.json) · [Pixel sensitivity](../work/semester-project/calibration-audit-replay/pixel-sensitivity.json) · [Previous input diagnostic](../work/semester-project/calibration-audit-replay/old-input-diagnostic.json)

The registered EllSeg fit scored between 9.38° and 10.25° when assuming a focal length between 0.75 and 3 times frame width and refitting the rotation on training glints. A separate implementation of the paper's Gaussian-smoothed radial edge operator, using EllSeg initialization and automatically selected visible arcs, increased the median from 9.56° to 33.24° on the 326 glints that both registration variants could trace. It moved the unsigned tilt estimate by 6.51° at the median. The paper initializes the ellipse and selects arcs manually. These numbers describe the automatic implementation on these JPEGs. [Focal-length sensitivity](../work/semester-project/calibration-audit-replay/focal-sensitivity.json) · [Radial operator comparison](../work/semester-project/calibration-radial-operator/matched-comparison.json)

The paired benchmark uses the same ten public C12 identities and the 149 measured light responses per subject. It fits the light-rig azimuth origin from left–right face brightness, distributes ambient energy to the rig using the published first-order formula, and spreads the lamp over the three nearest LEDs. As in LightMatch, the pair shares exposure. Frozen DINOv3 ViT-B/16 at 336 pixels encodes 441 patch tokens per view. An eight-query, two-block head outputs nine spherical harmonic coefficients for each image. The training objective supervises the first four, and subtracting the first-order predictions isolates the lamp. Each of the two complementary folds has five training people and five test people, 1,500 train pairs and 400 test pairs. The test composition, architecture and training budget are shared across each input condition. [LightMatch §4–6 and Appendix B](https://arxiv.org/html/2611.22005v1#A2) · [Published POLAR light table](https://github.com/Rex0191/POLARNet/blob/main/OLAT_data_processing/light/light_157.txt) · [Paired experiment](../scripts/lightmatch_paired_audit.py)

This is a reproduction of the published real-face procedure with explicit choices where the authors did not release the inputs. The 300 verified Poly Haven assets form a replacement 270/30 split. Subjects alternate by sorted ID. A separate 100-pair validation set uses training identities and distinct panoramas. The implementation uses inverse sRGB on the source JPEGs, spherical Voronoi LED areas, equal weights for the three nearest LEDs, a shared percentile exposure, log-uniform lamp-to-ambient ratios from 0.5 to 4, and AdamW with 16 pairs per step and MSE on the first four coefficients. The synthetic initialization and replay are absent because the original 4,000 FLAME render pairs and rendering assets were unavailable. Reported four- and twenty-epoch scores measure real-pair training at the paper's real-phase learning rate of 0.0001. The paper's 8.2° median on the real-face task used both training stages. The paired shuffle uses the same within-aperture permutation in both exposures and retains the valid mask. [LightMatch, Table 1](https://arxiv.org/html/2611.22005v1#S5) · [Poly Haven split manifest](../work/semester-project/lightmatch-calibration/polyhaven.json)

An exactly zero first-order difference uses the same frontal fallback for every input. Differences are counted before fallback so the score keeps all test pairs. The strongest-highlight optical rule scores only the pairs in which it accepts a peak. It accepted 545 of 800 pairs. On those same pairs its error went from 13.85° for nominal rays to 15.56° for registered rays. The share of accepted pairs was 386 of 399 for lamp angles inside the original optical calibration window and 159 of 401 outside that window. The three-LED approximation itself puts the realized lamp direction 4.29° from the continuous requested direction at the median. [Scoring revision](../work/semester-project/lightmatch-calibration/evaluation-revision.json)

| Imaging input | Median error by epoch 4 | Median error by epoch 20 | Median error by epoch 60 |
|---|---:|---:|---:|
| Portrait | 20.11° | **14.57°** | **14.55°** |
| Nominal corneal rays | 62.52° | 41.74° | — |
| Registered corneal rays | 64.29° | 51.11° | 53.47° |
| Shuffled registered corneal rays | 65.33° | 71.01° | — |
| Portrait and registered rays | 19.44° | 16.58° | — |
| Portrait and shuffled rays | 20.32° | 15.36° | — |

The table pools 800 held-out pairs across both folds and uses one seed. Checkpoints minimize SH validation MSE within each budget. The 4-, 20- and 60-epoch budgets are 376, 1,880 and 5,640 optimizer steps per fit. Ordered corneal rays reduced median eye-only error by 19.90° at the 20-epoch budget, with a descriptive subject-bootstrap interval of [10.94°, 27.26°]. Adding registered rays increased error by 2.01° over the portrait alone [−0.90°, +4.09°]. Compared with adding shuffled rays, adding ordered rays increased error by 1.22° [−0.73°, +2.78°]. The calibration improved the learned eye-only estimate in one fold and worsened it in the other. The 60-epoch refits had lower validation SH error with essentially unchanged portrait error and higher pooled registered-eye error on held-out people. [Pooled scores and intervals](../work/semester-project/lightmatch-calibration/benchmark.json) · [Training-budget figure](../work/semester-project/lightmatch-calibration/paired_benchmark.png)

From the repository checkout with the staged C12 and EllSeg assets:

```bash
py=work/real-data-pilot/env/bin/python
"$py" -m scripts.polar_calibration_audit work/semester-project/calibration-audit-replay
"$py" -m scripts.polar_limbus_operator_audit
"$py" -m scripts.lightmatch_polyhaven
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 "$py" -m scripts.lightmatch_paired_audit --train
"$py" -m scripts.lightmatch_fusion_audit
"$py" -m scripts.lightmatch_long_fit
"$py" -m scripts.lightmatch_audit_report
```

## Reproduce

The jobs used PyTorch 2.7.1, CUDA 12.8, and timm 1.0.27. The existing Yale and POLAR ray inputs carry the geometry and light labels. The stage script joins whole photos to those exact rows and locks the source files.

```bash
py=work/real-data-pilot/env/bin/python
study=work/semester-project
native=work/polar-pilot/027/01/C11

"$py" -m scripts.lighting_modality_inputs yale "$study/yale-olat/extended-cropped.zip" \
    "$study/yale-ray-training" "$study/yale-full-images"
"$py" -m scripts.lighting_modality_inputs polar "$study/polar-preview" \
    "$study/polar-ray-training" "$study/polar-full-images" --native "$native"
"$py" -m scripts.lighting_modalities "$study/yale-ray-training" "$study/yale-dinov3-repro" \
    --photos "$study/yale-full-images"
"$py" -m scripts.lighting_modalities "$study/polar-ray-training" "$study/polar-dinov3-repro" \
    --photos "$study/polar-full-images" \
    --settings held-out-people held-out-people-and-lamps held-out-people-and-expression
"$py" -m scripts.lighting_modalities "$study/polar-ray-training" "$study/polar-dinov3-large-repro" \
    --photos "$study/polar-full-images" --backbone large --regimes frozen-dinov3 --feature-batch-size 96 \
    --settings held-out-people held-out-people-and-lamps held-out-people-and-expression
"$py" -m scripts.lighting_modalities "$study/polar-ray-training" "$study/polar-large-scratch-repro" \
    --photos "$study/polar-full-images" --backbone large --regimes scratch \
    --microbatch-size 16 --settings held-out-people-and-lamps --seeds 0

lyf="$study/light-your-face"
"$py" -m scripts.lightyourface_composites "$lyf/LYF-EditVal.tar.gz" "$lyf/pilot-data" "$lyf/composite-pilot-data"
"$py" -m scripts.lighting_modalities "$lyf/pilot-data" "$lyf/dinov3-pilot-repro" --synthetic --seeds 0
"$py" -m scripts.lighting_modalities "$lyf/composite-pilot-data" "$lyf/dinov3-composite-repro" --synthetic --seeds 0
"$py" -m scripts.lighting_modalities "$study/polar-ray-training" "$study/polar-dinov3-transfer-repro" \
    --photos "$study/polar-full-images" --settings held-out-people \
    --initialize-from "$lyf/dinov3-composite-repro/synthetic-source-holdout"

"$py" -m scripts.fill_light_auxiliary stage "$lyf/train.tar.gz" "$lyf/train-data-repro" --workers 12
"$py" -m scripts.lighting_modalities "$lyf/train-data-repro" "$lyf/dinov3-full-repro" \
    --synthetic --epochs 4 --batch-size 128 --seeds 0
"$py" -m scripts.lighting_modalities "$lyf/train-data-repro" "$lyf/dinov3-large-full-repro" \
    --synthetic --backbone large --regimes frozen-dinov3 --epochs 4 --batch-size 128 \
    --feature-batch-size 96 --seeds 0
```

![Yale B error and within-15-degree accuracy by input and backbone size](../work/semester-project/yale-dinov3-scale-report/comparison.png)

![POLAR error and within-15-degree accuracy by input and backbone size](../work/semester-project/polar-dinov3-scale-report/comparison.png)
