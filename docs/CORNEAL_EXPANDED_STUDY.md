# Lighting and scene reconstruction from corneal RGB

The studies use RGB scene images recovered from the two eyes with the [corneal image formation and stereo procedure](CORNEAL_STEREO.md). They test two questions. Can these images improve estimates of the illumination falling on a portrait? Can two eyes recover scene information that an independent reflected image leaves ambiguous? [Nishino and Nayar, IJCV 2006](https://cave.cs.columbia.edu/Statics/publications/pdfs/Nishino_IJCV06.pdf)

The historical CNN geometry run was stopped. The [high-resolution ViT study](CORNEAL_HIGH_RESOLUTION.md) defines its replacement.

The [initialization comparison](CORNEAL_TRANSFER_STUDY.md) repeats these input settings at the same effective batch and compares ImageNet transfer with scratch.

The current [compact ViT and frozen-head experiment](CORNEAL_LIGHTING_VIT.md) covers lighting. The five geometry models in this document are a separate scratch-trained comparison on 48 × 48 simulated recovered views. The [native RGB export](../work/corneal-native-rgb/captures/manifest.json) contains the real two-eye images for a higher-resolution track. The released captures supply image observations and estimated eye geometry, with no independent metric-depth references.

## Full-channel lighting

Three models compare the portrait, all recovered images alone, and the portrait with all recovered images. The joint eye encoder receives 28 channels. They include both independently recovered RGB views, both views warped by the fixed-depth stereo baseline, both epipolar-aligned RGB views, the support masks, and the explicitly matched right-eye RGB and its confidence. The targets are linear RGB radiance over all 149 sampled rig directions, key and fill directions, and key width. The evaluation reports angular localization, source recovery at a development-set false-alarm threshold, relative radiance error, and error in RGB spherical harmonics through order 2. The lamp-space maps represent the light stage sampling of the environment.

The effective optimizer batch is **256**, following the published SPLiT spherical-lighting setup. One optimizer update accumulates gradients from eight 32-image microbatches. The portrait backbone's batch-normalization statistics are calculated within microbatches. Each run sees 257 full batches per epoch for 48 epochs, or **12,336 updates** and **3,158,016 image presentations** per model. The source pool has 65,916 training renders per fold. The 124-row remainder at each epoch is excluded by a fresh deterministic shuffle. The schedule covers five folds and two seeds and uses the same frozen POLAR trial, subject and panorama splits as the existing batch-64 stereo ablation. [SPLiT paper and supplement](https://costrice.github.io/pdfs/split.pdf) · [Full lighting training](../scripts/corneal_lighting_joint.py) · [Training log](../work/corneal-lighting-joint/train.log)

## Metric depth, near–far ordering, and novel views

The dataset contains 65,536 training, 4,096 development, and 8,192 test scenes. Disjoint camera–eye configurations are used for training, development, and test. The renderer starts with native camera pixels and traces off two ellipsoidal corneas to textured planes and spheres. It varies eye and camera pose, calibration error, depth, texture, iris contamination, and exposure. In the test split, the range of background slant and iris contamination is wider. The known scene yields metric forward depth, foreground masks, and a reference image at the midpoint between the eyes. The data are simulated with parametric geometry and a limited texture generator. [Dataset protocol](../work/corneal-geometry-study/dataset/protocol.json) · [Scene renderer](../scripts/corneal_geometry_data.py)

| Input | Test |
|---|---|
| One recovered image | Metric and appearance cues available from one eye |
| Two independent recovered images | The value of the second eye with no explicit matching |
| Two views plus a central stereo cost volume | The value of a simple pinhole depth search |
| The two RGB epipolar images | The value of the paper's epipolar image coordinates |
| All recovered views plus noncentral stereo cost | Whether physical ray origins help a joint model |

The deterministic comparisons include a training-median depth prior and central and noncentral photo-consistency sweeps. The learned models each use an effective batch of **256**, accumulated from sixteen 16-image microbatches, and train for **48 epochs and 12,288 updates**, repeated with two seeds. The outputs are metric depth, an interpolated midpoint RGB image, and a foreground mask. Metrics include depth error by distance, gross left–right depth ordering on scenes with a reference separation of at least 200 mm, foreground overlap, and held-out novel-view PSNR. The geometry blocks keep losses on the same reference maps and differ only in their inputs. [Geometry training and evaluation](../scripts/corneal_geometry_train.py)

On the 8,192 simulated test scenes, noncentral stereo reduced mean absolute depth error from 1.90 m to 0.83 m for surfaces within 0.65 m. For surfaces at 1.50 m and beyond, error increased from 0.65 m to 1.75 m. A development-selected gate used stereo on 6.2% of held-out pixels and used the training median elsewhere. It improved relative depth error from 0.522 to 0.498 and increased overall absolute error from 0.77 m to 0.81 m. These comparisons use fixed geometry and photometric matching. The learned comparisons are reported from their held-out runs after training. [Deterministic comparisons](../work/corneal-geometry-study/physics-baselines.json) · [Confidence gate](../work/corneal-geometry-study/calibrated-depth-gate.json) · [Geometry training log](../work/corneal-geometry-study/train.log)

The paper-style pipeline with automatic patch matches and ray triangulation measured 3.4% of the midpoint depth pixels in this simulation. Absolute error on those retained pixels was 1.73 m. The same-row approximation and local matching together are a weak dense-depth baseline at the simulated calibration and aperture settings. [Paper-style correspondence baseline](../work/corneal-geometry-study/paper-epipolar-baseline.json)

For novel-view color on the same scenes, PSNR was 13.47 dB with one eye, 13.97 dB from averaging the two independent views, 14.07 dB with the fixed one-meter warp, and 14.13 dB when the warp was given reference depth. Under this raster and contamination model, recovering exact depth for the warp provides a small additional gain over simple two-view blending. [Novel-view diagnostics](../work/corneal-geometry-study/novelview-limits.json)

## Geometry from measured eye photographs

The real-capture experiment triangulates mutually matched RGB pixels from the 55 staged EyeNeRF stereo pairs. It exports colored point clouds in the estimated stereo coordinate frame and records parallax, support, and the gap between matched rays. The filters retained at least one point in 38 photographs and 1,772 points in total. The archive has no independently surveyed point positions or depth maps. These reconstructions demonstrate the procedure on real photographs. The parametric dataset provides the metric-accuracy test. The EyeNeRF paper uses several images of a moving subject to train a radiance field and jointly fit iris texture. [EyeNeRF authors' project](https://world-from-eyes.github.io/) · [Capture reconstruction and point clouds](../work/corneal-geometry-study/real-points/captures.json)
