# Reverse Cinematography
## A controlled test of corneal imaging for portrait lighting estimation

**Project plan · Two weeks · One RTX 4090 · One 1 TB drive**

### Research question

On a single portrait with a usable corneal fit, does an explicit reconstruction of the eye reflection improve a frozen pretrained portrait-lighting estimator? We care about three outcomes: the direction of the key light, its apparent angular size, and whether the estimator recovers additional sources, with greater credit for stronger sources.

The controlled benchmark will use existing portraits with calibrated lighting. Measured indoor portrait/HDR pairs will test transfer when available. Twelve film stills will illustrate what the estimates change about our reading of a shot. The recorded lighting in the datasets supports the quantitative claims. The film analysis offers plausible interpretations supported by visible evidence.

### Hypotheses and limits

- **H1.** Adding the corneal image reduces dominant-source direction error. We expect the clearest benefit for sources visible in a well-resolved glint.
- **H2.** The added measurement improves recovery of secondary sources, especially when two distinct highlights are visible in the corneal image. Report any gain in recall alongside false positives.
- **H3.** Gains depend on the source's angular extent, separation from other sources, and strength relative to the key. The map may help localize a narrow source while the face provides better evidence for the extent of a broad source.
- The main comparison tests the complete corneal pipeline. It combines dedicated access to eye pixels, spatial rectification, and a visibility mask. Isolating the effect of rectification alone would require a raw-eye ablation in a follow-up.
- The output describes relative radiance by direction. In film, similar maps can arise from different fixtures, distances, and modifiers. Name an exact fixture only when independent shot documentation supports it.

## 1. Dataset selection and the 1 TB constraint

| Priority | Dataset | Intended use and acceptance check |
|---|---|---|
| 1 | **POLAR** | First choice for a multi-identity benchmark. Inspect one native frontal neutral capture, the lighting and camera metadata, and the available archive sizes. The release lists complete data for over 50 identities and labels its Hugging Face release preview-only. The documented pipeline downsamples images. Preserve native eye crops before that step. [Release and processing](https://github.com/Rex0191/POLARNet/blob/main/OLAT_data_processing/README.md) |
| 2 | **FaceOLAT** | Parallel access path. The public repo reports about 9 TB of raw captures for all views and identities. It documents subject-level processing. The smallest downloadable unit remains unverified. Use it if one frontal take or one subject can be staged and processed within the disk and time budget. Measure peak space during EXR extraction. [Repository](https://github.com/prraoo/FaceOLAT) · [Access request](https://gvv-assets.mpi-inf.mpg.de/FaceOLAT/?page_id=12) |
| 3 | **BecomingLit** | Storage-friendly calibrated fallback after approval. The downloader selects participants, sequences, and cameras and previews the transfer size. Use one camera and the most static usable sequence per participant. Verify alignment and use the 40-position rig for direction and well-separated-source tests. Report width only where sampling supports it. [Download guide](https://github.com/jonathsch/becominglit-dataset) |
| Parallel | **SPLiT Faces and Light** | Request the measured portrait/HDR pairs on day one. The 84 indoor pairs span nine scenes. Verify native eye detail and panorama registration. Use them as a real-scene transfer test for a light-stage-trained model, or as a room-grouped pilot if no light-stage release is usable. [Data and access](https://github.com/costrice/split#split-faces-and-light-dataset) |
| Immediate pilot | **USC Facial Reflectance Field Demo** | Start with one of the small direct-download facial archives while access requests are pending. Verify decoding, direction indexing, and visible catchlights. Use successful captures for a known-light optics check. Scale to a small learned study only if enough distinct people pass. [Archives and demo source](https://vgl.ict.usc.edu/Software/FaceDemo/) |
| Optics-only fallback | **Seeing the World through Your Eyes** | Use existing close-up captures to test segmentation and inspect reprojection. If usable paired portrait/light references never arrive, present the optics and film analysis as feasibility work and leave the quantitative estimator question open. [Capture release](https://github.com/HadiZayer/eyenerf) |

**Day-three decision.** A usable sample must contain native eye pixels, traceable light directions or a registered HDR reference, and camera geometry sufficient for a shared directional coordinate system. The pilot must show a moving glint or another identifiable reflection responding coherently to known light positions. Log download size, peak disk use, time per take, and the fraction of usable eyes. Choose the highest-priority dataset whose measured throughput and remaining free space support the schedule. If several are viable, prioritize independent identities and eye quality.

**Batching.** Work through one subject or one frontal take at a time. Retain crop coordinates, native-resolution eye regions, color/lighting/camera calibration, split and source labels, verified face inputs, and derived maps. Reclaim expendable intermediates after validating the derived outputs and recording how to reproduce them. Budget for the archive, extracted frames, and relit products to coexist during the pilot. As a scale check, 3,488 uncompressed 512 × 512 RGB portraits at 16 bits per channel are about 5.5 GB before eye crops and metadata. Archive packaging and peak extraction are the main storage uncertainties.

## 2. Controlled cohort and capture design

Target **50 usable identities** and roughly 3,500 labeled portraits. The table gives planned pairing counts before image exclusions. Select enough identities from the existing captures to approach the target after fit exclusions, where availability allows.

| Split | Identities | Lighting setups per identity | Planned pairs |
|---|---:|---:|---:|
| Train | 30 | 80 | 2,400 |
| Validation | 8 | 40 | 320 |
| Test | 12 | 64 | 768 |
| Total | 50 | | 3,488 |

Select one neutral expression and one frontal view per identity using the same rule. Split identities and lighting families independently before generating composites. Keep nearby variations of one arrangement, exposure variants, and rotations of the same panorama within a split. Use the same held-out setups across test people. Reusing calibrated rig positions as a basis supports a claim about new people and new combinations of lights. Interpolation to unmeasured rig directions would be a separate claim.

For each setup, combine measured one-light-at-a-time responses in linear light using the dataset's calibration and relighting procedure. Use the actual applied light weights and directions as ground truth. Apply the fixed input exposure and tone map after compositing. Confirm with the pilot that source highlights survive decoding, alignment, and compositing. Preserve calibrated color and native sampling around the eyes.

- **32 test setups with one dominant lobe.** Vary direction and width, from a small hard key to a broad window-like source. Use isolated rig elements to check direction and clusters of adjacent elements to study width.
- **32 test setups with multiple lobes.** Vary separation and secondary-to-key energy ratio independently. Include scenes with one strong key and a weak fill or practical. Define source groups before rendering.
- **Optional stress tests.** Oblique gaze, smaller eyes, darker exposures, and mixed color. Label these separately from the main frontal benchmark.

If processing is slow, keep the identity split as broad as possible and reduce setups per person first. With a small but usable cohort, use identity-disjoint folds and independently held-out lighting families. If only one person is usable, report an optics pilot.

For measured SPLiT portraits, hold out entire rooms for any adaptation experiment and document which identities overlap. If there are too few independent rooms for training, validation, and testing, compare frozen SPLiT with a fixed corneal correction. That fallback blends normalized corneal luminance into the SPLiT map only where the visibility mask is valid, followed by map renormalization. Pick the blend weight from 0.25, 0.5, and 0.75 on development rooms using directional map loss. Lock it before scoring the remaining rooms. Label this as an exploratory fixed-fusion pilot.

## 3. Corneal measurement and inclusion criteria

1. Crop the iris region from native pixels. Use **SAM 3 image** to propose visible iris boundaries in a tightly restricted eye region. Use **SAM 2.1 Hiera Large** if SAM 3 access or development-fit quality is insufficient. If both fail, hand-mark the visible limbus consistently on a predefined subset without looking at light labels or model errors. Validate the chosen workflow against a small manually checked development set. [SAM 3](https://github.com/facebookresearch/sam3) · [SAM 2.1](https://github.com/facebookresearch/sam2)
2. Fit the limbus and recover the pose of the ellipsoidal cornea using **Nishino and Nayar's corneal imaging system**. Reproject valid eye pixels using the reflected directions from the fitted geometry. Keep the reconstructed RGB image and a visibility mask. Keep iris contamination, saturation, and pose error visible in qualitative examples. [Corneal imaging paper](https://cave.cs.columbia.edu/Statics/publications/pdfs/Nishino_IJCV06.pdf)
3. Freeze fit-quality thresholds on development images using boundary support and geometric residual. If both eyes pass, use the eye with the larger visible iris area in native pixels. If only one passes, use it. If neither passes, discard the portrait from every quantitative condition. Count excluded people, excluded portraits, and unique geometric fits separately.
4. Reproject the cornea, SPLiT prediction, and ground truth onto the same **32 × 64 elevation-by-azimuth grid over the camera-facing hemisphere**. Use solid-angle weights. Verify axes and signs on known left, right, and high development lights and lock registration before evaluation. Use available calibrated camera intrinsics and document approximations for film. Apply known panorama registration consistently, with no per-image peak alignment to the answer.

## 4. Pretrained model and controlled intervention

The **pretrained face encoder and estimator** are **SPLiT's released indoor face-intrinsics and lighting networks**, frozen throughout. Its default processing masks out the eyes and maps facial shading and specular information into directional representations. Use the official face crop, mask, and appearance-processing path for the benchmark and demos. This baseline deliberately uses the released facial estimator and tests whether a corneal measurement improves it. The result applies to this estimator and input pipeline. [SPLiT code and weights](https://github.com/costrice/split)

The **trainable map encoder and decoder** are a small, conventional **U-Net**. Use three levels with 32, 64, and 128 channels, two 3 × 3 convolutions per level, GroupNorm with eight groups, ReLU, skip connections, and a three-channel residual output. Use the same seven input channels and the same trainable architecture in all conditions. The three SPLiT channels and three corneal channels sit on the same directional grid. The seventh channel is corneal validity. [U-Net reference](https://arxiv.org/abs/1505.04597)

| Model condition | Channels and starting map | Purpose |
|---|---|---|
| **Face only** | SPLiT RGB plus four zero corneal channels. Start from the SPLiT map. | Matched control for adaptation to the dataset. |
| **Face + cornea** | Identical SPLiT RGB plus the corneal RGB and validity mask. Start from the same SPLiT map. | Main intervention. |
| **Cornea only** | Zero SPLiT channels plus corneal RGB and mask. Start from a fixed uniform map. | Measure what the corneal pipeline can support by itself. |
| **Frozen SPLiT and geometry-only reprojection** | Original predictions without a trained correction. | Show what the correction adds to each source of evidence. Geometry-only has partial coverage. |
| **Optional general-image reference** | LuxDiT single-image checkpoint on the same face crops if it fits on the 4090. DiffusionLight-Turbo is the lighter fallback. | Compare to a recent released estimator if time permits. |

Use **Face + cornea versus Face only** for the headline claim. The matched head controls for the effect of learning a correction to SPLiT. The experiment reuses SPLiT's pretrained face representation and adds a small map-space head. The optional reference provides a modern modeling comparison while leaving the causal comparison unchanged. [LuxDiT](https://github.com/nv-tlabs/LuxDiT) · [DiffusionLight-Turbo](https://github.com/DiffusionLight/DiffusionLight-Turbo)

### Training recipe

| Decision | Default |
|---|---|
| Target scaling | Divide each HDR map by its own solid-angle-weighted mean luminance using one scalar across RGB. Preserve within-map relative color and intensity. Corneal input is fixed linearized RGB as available from the input image, with zeros outside the visibility mask. |
| Prediction | Predict a residual in log1p radiance space. Zero-initialize the final layer. Convert back to nonnegative radiance and apply the same relative-radiance normalization before loss and scoring. |
| Supervised loss | Solid-angle-weighted mean absolute error between log1p predicted and reference relative RGB radiance. Use source metrics for evaluation. |
| Optimizer | AdamW, learning rate 0.001, weight decay 0.0001, batch size 32, cosine decay over a maximum of 40 epochs. Train only the U-Net. |
| Model selection | Select lowest validation map loss. Stop after eight epochs without improvement. Freeze source-detection and fit thresholds on development data before looking at test results. |
| Seeds | Run seeds 0, 1, and 2 with paired initializations and minibatch order across conditions. Show seed spread separately from variation across people and setups. |
| Augmentation | Use the planned variation in lighting setups. Use one common appearance-processing policy in the main benchmark. Keep exposure and gaze stress tests separate. |

The numerical defaults are course-project settings for the correction head. Record the used checkpoint, model revisions, split manifest, and any validation-driven changes. [AdamW reference](https://arxiv.org/abs/1711.05101)

## 5. Evaluation and analysis

### Direction and extent

For single-dominant-source scenes, apply the same fixed angular smoothing to predictions and reference maps. Find the connected component containing the luminance maximum above half the peak. Estimate its direction as the solid-angle- and luminance-weighted spherical centroid. Use geodesic angular error in degrees. Measure the region's solid angle and convert it to the diameter of a spherical cap of the same area. Report angular width error only when the reference source occupies enough sampled rig directions to be resolvable. Fix smoothing, resolution cutoff, and the rules for degenerate predictions on validation data. Use one predefined evaluation region across models and report a separate breakdown by corneal visibility.

### Multi-source recovery with diminishing returns

Treat each intended light group in the calibrated reference as one source. Use each group's integrated incident luminance contribution over solid angle as its energy. On validation, fix the minimum detectable peak prominence, a matching tolerance tied to rig sampling, and the minimum qualifying reference source strength. Apply the same peak rules to every model. Match predicted centers one-to-one to reference centers within the angular tolerance, maximizing the number of valid matches and then minimizing total angular error. One predicted blob can match at most one reference source.

**Dominance-weighted source recall** is the sum of energies of matched reference sources divided by total annotated reference source energy. Recovering a 70% key earns 0.70. Adding a 23% fill raises the score to 0.93. Finding the final 7% practical raises it to 1.00. Report unweighted recall, precision, and matched-source angular error alongside it. For maps with zero detections, record zero recall and retain the zero-detection count alongside pooled precision.

### Reporting

- Report paired deltas between Face + cornea and Face only on the identical test portraits. Show performance by person and lighting family. If the sample supports uncertainty intervals, resample identities and lighting families as groups. Treat seed spread as a separate training reproducibility check.
- Main plots show dominant direction and width error, plus change in dominance-weighted recall by secondary-to-key energy ratio. Break out close versus well-separated sources. Show representative gains, ties, and failures.
- For the measured indoor transfer test, use aligned directional error and paired map examples. Report source-level numbers only where reference source regions can be annotated independently of model outputs. Group results by room.
- If corneal guidance helps primarily on visible glints or a few people, report that as a conditional result. If direction improves while precision falls, report the tradeoff. Small or uncertain effects remain inconclusive. The fit coverage and optical diagnostics are part of the result.

## 6. Twelve-film gallery

Select one frame and one backup per film using shot interest, native eye detail, and geometry fit. Record title, version and timecode when available. Before viewing any predictions, write a short reading of the key direction, apparent source size, and possible secondary sources. Then present the full still, tight crop, corneal reprojection and mask, face-only estimate, and cornea-assisted estimate. Draw attention to the details that change the lighting interpretation and cross-check them against visible cheek shading, cast shadows, and glints. Preserve the title in the gallery if the fit fails and show the failed fit as such.

| Film | Candidate shot or question |
|---|---|
| *Moonlight* | The look back toward camera. Compare the apparent key direction in the eye with the light across the turned face. |
| *The Godfather* | Michael's close-up. How much can the eye contribute where the face is dark? |
| *Get Out* | The crying close-up. Compare source extent with the corneal evidence and note where tears complicate it. |
| *The Passion of Joan of Arc* | A Falconetti close-up. Use the placement and extent of bright regions in monochrome. |
| *Vivre sa vie* | A sharp Nana close-up. Compare key and fill across the face. |
| *Persona* | A close-up with clear directional modeling or split light. Check what the eye contributes to the lighting reading. |
| *Come and See* | A direct close-up of Flyora. Compare the reconstructed light with the broad tonal structure of the face. |
| *A Clockwork Orange* | Alex's opening close-up. Look for the dominant source direction. |
| *Casablanca* | An Ilsa close-up. Ask how sharply the key direction and apparent width can be constrained. |
| *Battleship Potemkin* | An Odessa Steps close-up with usable eyes. Test how much survives in monochrome and in the chosen transfer. |
| *In the Mood for Love* | A warm interior close-up. Look for separate bright regions consistent with a key and a practical or fill. |
| *Apocalypse Now* | A close-up of Kurtz emerging from shadow. Check what the eye adds when the visible face carries little light. |

## 7. Two-week execution and final deliverables

| Window | Scientific milestone |
|---|---|
| Days 1–3 | Start the access paths in parallel. Run the direct-download optics pilot. Measure download and peak disk capacity per take, verify known-light reprojection, and select a viable dataset tier. |
| Days 4–6 | Freeze identities, setup families, camera conventions, fit exclusions, and evaluation rules. Prepare the baseline predictions and verify the complete paired workflow on validation examples. |
| Days 7–10 | Train the three matched conditions and lock validation-selected checkpoints. Evaluate held-out people and setups once. Run the measured indoor transfer test if the pairs are usable. |
| Days 11–14 | Produce paired plots and coverage counts. Analyze successes and failures. Complete the twelve-shot gallery and assemble the report. |

The final deliverables are **a reproducible split and metric protocol, paired quantitative results appropriate to the available dataset tier, an optical feasibility analysis, and twelve film case studies**. The centerpiece is a plot of how much the cornea helps recover a weaker light as it gets dimmer, accompanied by the direction and width results for the key. If the data limit the study to a pilot, the report should give the measured limitation and the evidence that did survive.
