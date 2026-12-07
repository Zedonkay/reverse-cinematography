# Native-resolution corneal imaging

Use captures with native eye pixels, camera intrinsics and distortion tied to the exact raster, and light positions or directions registered to the camera. Matrix provenance matters. A calibration estimated with an independent target is suitable for quantitative testing when its reprojection error is verified. A per-person fit from known lights is a separate setup that requires additional captures. Preserve the role of each dataset in results.

## Dataset selection

| Dataset | Published calibration and sampling | Use in this project |
|---|---|---|
| BecomingLit | Full-frame intrinsics, metric world-to-camera transforms and registered positions for 40 lights. The tested camera declares a native raster of 2200 pixels wide by 3208 high. Downloads can select one participant, sequence and camera. | Start with one camera and an interval with low motion across the fully lit tracking frames. [Approval form](https://forms.gle/twwZCWDahDnjFzaTA) · [Data layout and calibration](https://github.com/jonathsch/becominglit-dataset#calibration-data) |
| EyeNeRF | Public 5472 × 3080 TIFFs with iris masks, ellipse proposals and per-frame focal estimates. The code derives focal length from EXIF and sensor width, uses a centered principal point, and initializes real frames with a shared placeholder pose. | Primary native-resolution optics and segmentation experiment. The release provides no independently verified lamp directions. [Paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Alzayer_Seeing_the_World_through_Your_Eyes_CVPR_2024_paper.pdf) · [Metadata generator](https://github.com/HadiZayer/eyenerf/blob/main/gen_masks_offline.py) · [Local resolution experiment](../work/semester-project/native-cornea/experiment/eyenerf/native-resolution.json) |
| FaceOLAT | 4K, 40 viewpoints, 139 subjects and 350 indexed frames per take in the extraction pipeline. The public camera XML contains focal length, principal point, distortion and camera poses. The 3DPR code references a separate rig light-position file. | Primary lighting source with approved download access. Subject 001 has calibration entries for all 40 cameras at 2160 × 4096. Cam02 has a principal point outside the frame. Check the selected cameras and matching light geometry before use. [Release and capture size](https://github.com/prraoo/FaceOLAT) · [Camera XML](https://github.com/prraoo/FaceOLAT/blob/main/calibration/README.md) · [Lamp file reference](https://github.com/prraoo/3dpr#dataset) · [Local XML audit](../work/semester-project/native-cornea/faceolat-camera-metadata.json) |
| POLAR preview | Public C12 JPEGs with indexed lamp directions and a median iris diameter near 30 pixels. Camera intrinsics and rig alignment are estimated locally. | Low-resolution held-out lamp and calibration stress test. [Optics audit](DINOV3_LIGHTING_ESTIMATION.md#corneal-calibration-and-the-paired-lightmatch-benchmark) |
| SPLiT and the staged Yale and USC facial releases | SPLiT supplies portrait/HDR pairs. The current assets lack verified camera models for scoring absolute reflected rays. | Keep these as portrait, environment, or low-resolution controls. [SPLiT qualification](SPLIT_DATA_QUALIFICATION.md) · [Public light stages](PUBLIC_LIGHT_STAGE.md) |

## Calibration procedure

1. Use the released lens model at the original orientation and resolution. For new captures, estimate camera intrinsics and distortion from multiple views of a printed checkerboard at the capture focus and zoom, then verify on separate views. Survey the camera-to-rig transform and light positions in the same coordinate system. When using a Metashape XML, handle its principal-point offsets, pixel-center convention, distortion and skew before converting native pixels to OpenCV rays. [Zhang camera calibration](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/tr98-71.pdf) · [Metashape camera model, Appendix D](https://www.agisoft.com/pdf/metashape-pro_2_2_en.pdf)
2. Use a dedicated limbus model to propose the full ellipse and SAM 3.1 to propose the visible iris aperture. Remove the eyelid arcs from boundary refinement. Keep both possible gaze signs until independent evidence resolves them. If simultaneous calibrated views exist, use shared 3D eye pose and multi-view limbus reprojection. With a single view, optically diverse known lamps can resolve the sign and refine pose. [EyeNeRF, §4](https://openaccess.thecvf.com/content/CVPR2024/papers/Alzayer_Seeing_the_World_through_Your_Eyes_CVPR_2024_paper.pdf) · [Subpixel corneal calibration](https://www.cs.purdue.edu/xrlab/assets/pdf/popescuCornealReflections_VISAPP2019.pdf)
3. Trace the native visible samples through the distortion-corrected camera and fitted ellipsoid. Preserve native RGB and source pixel coordinates for each valid ray. Compute the expected direction from the eye to the actual light position in the camera frame when metric light positions are available. The current POLAR fit instead uses the listed directional lights. If a dense learned representation is needed downstream, choose angular sampling from the measured eye resolution and retain sample counts.
4. Score a locked list of unseen lamps. Report detected-and-traceable coverage and matched angular error. Report held-out identities without personal calibration separately from eyes that use reserved calibration lamps.

## Held-out POLAR calibration

The fit freezes camera intrinsics and the rotation estimated from other people. It resolves the ellipse's two gaze signs and uses a robust loss to refine pitch, yaw, projected center and depth for each eye with known calibration lamps. Four- and eight-lamp subsets are chosen for spatial diversity using calibration directions alone. The last row uses 11–16 accepted calibration lamps per eye. Each row compares the same 336 test glints from ten people. [Calibration fit and metrics](../work/semester-project/native-cornea/pose-calibration.json)

| Method | Median of subject-level median errors |
|---|---:|
| Circular iris with shared rotation | 12.79° |
| EllSeg ellipse with shared rotation | 10.25° |
| Personal sign and tilt fit | 5.45° |
| Personal center, depth and tilt with 4 lamps | 5.58° |
| Personal center, depth and tilt with 8 lamps | 4.90° |
| Personal center, depth and tilt with all available lamps | 4.72° |

With the eight-lamp fit fixed, switching the aperture from the earlier iris circle and eyelid polygon to EllSeg-guided SAM 3.1 increased usable detections from 340 to 350 out of 460 eye-lamp observations. Median error across the 340 shared observations was 4.92° and 4.86°, respectively. The same optics and glint thresholds were applied in both conditions. A twofold pixel reduction retained 259 of 375 opportunities with a native detection, compared with 340 at native resolution. Fourfold reduction retained three. The thresholds were held fixed to measure sensitivity of this detector. These counts describe test-time resampling, since geometry was calibrated from separate native frames. [Aperture comparison](../work/semester-project/native-cornea/polar-sam-aperture.json) · [POLAR resolution test](../work/semester-project/native-cornea/polar-resolution.json)

## Native EyeNeRF experiment

The expanded run uses 21 TIFFs containing 42 eyes from all six public capture sequences. It selects up to four frames per sequence from the released training metadata. Decode at 16 bits per channel and use the original 5472 × 3080 raster. SAM sees an 8-bit view for prompting. The optics use the original samples. The EllSeg and SAM 3.1 branch exports 1,390,764 native RGB samples, source pixel coordinates, reflected directions and surface-hit positions in millimeters. The hit positions use the EyeNeRF focal estimate and the model's limbus scale prior. [Frame and file manifest](../work/semester-project/native-cornea/experiment/eyenerf/selection.json) · [Native ray files and metrics](../work/semester-project/native-cornea/experiment/eyenerf/native-resolution.json)

| Sampling | Median iris diameter | Median ray shift for one pixel |
|---|---:|---:|
| Native | 254 px | 0.62° |
| Half | 127 px | 1.24° |
| Quarter | 63 px | 2.49° |
| Eighth | 32 px | 4.98° |

The shift is evaluated by finite differences through the same lens and ellipsoid, keeping the sampled physical region fixed. It measures sensitivity to localization error. The SAM 3.1 aperture had median IoU 0.949 against the publisher’s SAM-derived masks at native sampling. EllSeg’s visible estimate had IoU 0.815. This measures agreement with released masks. [Published mask procedure](https://github.com/HadiZayer/eyenerf/blob/main/gen_masks_offline.py)

## BecomingLit held-out lamp benchmark

The indexer reads one participant, sequence and camera directly from the released layout. It verifies the image raster against the calibration's width and height, reads the original pinhole intrinsics and OpenCV world-to-camera transform, and converts the surveyed positions from meters to camera-space millimeters. It pairs each single-light image with the fully lit frames that bracket it in the same camera, with at most the published three-frame interval. It reserves eight lamp IDs before looking at images and assigns all occurrences of a lamp to the same split. [Acquisition and calibration, §§3.2–3.3](https://arxiv.org/html/2506.06271#S3) · [Official loader](https://github.com/jonathsch/becominglit/blob/fae65e9e62137dfd3b1865b918898cb4a1c9ae41/becominglit/data/bl_dataset.py)

EllSeg and SAM 3.1 estimate pose and visibility from the bracketing frames. The scorer interpolates between them and applies an initial 2-pixel limit on observed limbus-center motion. It measures angular error at the actual corneal surface hit against the vector to the finite-distance LED. The optional personal fit uses only observations from the reserved lamps, with at least four usable distinct lamps for that eye. It reports the tracking-only and personal-fit results separately, with coverage and matched error on the same held-out samples. Keep native rays from the tracking-only pose for learned models so test lamp labels never determine their inputs. [Indexer and scorer](../scripts/becominglit_native.py)

Use the first authorized take to confirm that the delivered raster and frame mapping match the loader, inspect landmark motion, and check the detection counts across lamp sectors. Then freeze a subject-disjoint roster for the portrait-only, raw-eye, ordered-ray, and combined model comparisons. The EyeNeRF measurements remain the controlled resolution experiment. The real BecomingLit results depend on the approved download URL and archive password. The indexing and scoring workflow was exercised on a local fixture in the release format, and the finite-distance reflection was checked against an analytic surface point. Fixture scores do not enter the experiment.

## Reproduce

```bash
py=work/real-data-pilot/env/bin/python
native=work/semester-project/native-cornea/experiment/eyenerf
"$py" -m scripts.stage_eyenerf_sample --root "$native" --frames-per-sequence 4
"$py" -m scripts.eyenerf_native_resolution --root "$native"
"$py" -m scripts.cornea_pose_calibration
"$py" -m scripts.polar_native_glint_audit
"$py" -m scripts.polar_sam_aperture_audit
```

After approval, use the staged official downloader at `work/semester-project/native-cornea/experiment/becominglit-tools/bin/bl-data`. Its `list` and `list ID` commands show the participants and sequences. Preview one camera download before proceeding. Store the access URL in the official tool's private configuration and use the provided archive password locally. Set `participant_dir`, `sequence`, and `camera` to the selected unpacked release values.

```bash
job=work/semester-project/native-cornea/experiment/becominglit
"$py" -m scripts.becominglit_native index "$participant_dir" "$sequence" "$camera" "$job/plan.json" --stop 240
"$py" -m scripts.becominglit_native score "$job/plan.json" "$job/results" --export-rays
```
