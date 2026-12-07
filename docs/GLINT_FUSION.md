# Sparse corneal reflection and public known-light results

## SPLiT confidence-gated direction

We used the staged 150-portrait measured SPLiT release, its nine provisional scene groups, and the existing three held-out folds. Of these portraits, 99 had at least one passing eye fit, including 66 with two. Camera intrinsics and panorama registration retain the original study's approximations. [Measured SPLiT protocol](../work/real-data-pilot/split-only-experiment/REPORT.md)

1. Find the strongest compact positive luminance contrast inside each qualified native eye aperture. Compute a subpixel position from local contrast and reflect its camera ray at the fitted ellipsoidal cornea.
2. Perturb the limbus points by 0.6 native pixels and the glint centroid by 0.5 pixels, both specified as Gaussian standard deviations. Use 24 deterministic draws. Require a forward ray for at least 75% of the draws. Use the 90th-percentile directional change as sensitivity to these perturbations.
3. Reject disagreement above 16° between stable eye rays. Permit one eye when allowed by the rule. Reject an eye direction more than 45° from the face estimate. Blend unit directions or fall back to the original face estimate.
4. On each fold's development scenes, select the permitted angular spread from 5°, 10°, and 20°, whether both eyes are required, and the eye weight from 0.25, 0.5, and 1. Include a face-only rule. Minimize the mean paired angular-error change with equal scene weight. Freeze all three development selections before held-out scoring.

| Held-out portraits | Number | Face-only error | Gated error | Accepted |
|---|---:|---:|---:|---:|
| Full release | 150 | 26.39° | 26.34° | 22 (14.7%) |
| Eye-fit-eligible | 99 | 25.65° | 25.58° | 22 (22.2%) |
| Accepted by gate | 22 | 27.68° | 27.36° | 22 |

Fixed dense fusion gives 25.66° on the same 99 eligible portraits. The geometry-only peak of projected RGB gives 55.45°. The sparse gate's effect changed sign across folds, ranging from a 0.26° reduction to a 0.38° increase. Only one or five development corrections supported each selected rule. These results provide little evidence that the gate improves direction estimates on this dataset. The estimated perturbation spread concerns local pixel and fit noise. Panorama registration, gaze sign, and systematic highlight misidentification remain sources of error. This is a follow-up on previously studied scenes. [Held-out scores and fixed rule sweep](../work/semester-project/split-glint-fusion/summary.json)

## Public OLAT alternatives

| Release | Access checked | Role in this project |
|---|---|---|
| **Yale Face Database B, Illinois subset** | Downloaded 260 grayscale images across four frontal subjects. Each subject has 64 direction-labeled flashes and one ambient frame, with 168 × 192 crops. | Direct real-image check of relative glint angles. Small iris footprints and unavailable cropped intrinsics limit absolute calibration. [Yale release](https://www.cs.yale.edu/cvc/projects/yalefacesB/yalefacesB.html) · [Illinois download page](https://slazebni.cs.illinois.edu/fall24/assignment4.html) |
| **USC Light Stage 2.0 Facial Reflectance Field Demo** | Downloaded and decoded the Andrew and Emily archives at the supplied 384 × 576 resolution. | Independent demonstration across a 32 × 16 indexed lighting grid. Released demo data are lossy and the camera intrinsics and camera-to-grid convention remain unverified. [USC downloads](https://vgl.ict.usc.edu/Software/FaceDemo/) · [Decoder audit](../work/semester-project/usc-olat/results/usc-inspection.json) |
| **BecomingLit** | The official downloader requires a link issued after approval. | Stronger substitute when approved. Supplies camera intrinsics, extrinsics, and light positions, and supports downloading by subject, camera, and sequence. [Official download and calibration guide](https://github.com/jonathsch/becominglit-dataset) |
| **FaceOLAT** | Registration and login required. | Large, higher-resolution alternative if access and staging can be arranged in time. [Dataset access](https://gvv-assets.mpi-inf.mpg.de/FaceOLAT/) · [Processing](https://github.com/prraoo/FaceOLAT) |

### Yale B relative-angle pilot

Mark approximate iris centers and radii on the central flash frame of each of the four subjects. For each eye, trace glints on the six horizontal lamp positions at ±10°, ±25°, and ±50°. Assume frontal corneal orientation toward the camera and a crop-centered pinhole camera with focal length 1.5 times image width. Use the Nishino–Nayar ellipsoidal surface for the ray intersection. Score the absolute difference between the separation of two traced rays and the published separation of their lamps. Relative separation is invariant to a shared frame rotation. It still depends on the assumed eye and camera parameters.

The automatic detector returned 48 candidate rays. Their 120 within-eye lamp-pair comparisons have a median absolute separation error of 7.1°. The image review retained **43 of 48 eye observations**. Two corresponded to a blink, two to a capture Yale flags as corrupt, and one to a bright edge mistaken for a glint. The 95 pairs of reviewed rays have a **6.0° median absolute separation error**. These pairs reuse images and provide a four-person optical pilot. [Scores and exclusions](../work/semester-project/yale-olat/direction-pilot.json) · [Review sheet](../work/semester-project/yale-olat/detector-review.png) · [Yale corruption notice](https://www.cs.yale.edu/cvc/projects/yalefacesB/corrupt.html)

If the approved POLAR archives are unavailable by the staging deadline, use Yale B for the controlled relative-angle result and SPLiT for the real-scene intervention. The public POLAR preview supports the separate resolution assay. Absolute directions across camera views require native intrinsics and verified rig registration. [Semester project plan](SEMESTER_PROJECT.md)

## Reproduce

```bash
pilot=work/real-data-pilot
py="$pilot/env/bin/python"
root=work/semester-project
PYTHONPATH="$PWD:$PWD/$pilot" "$py" -m scripts.split_glint_fusion "$root/split-glint-fusion"
"$py" -m scripts.yale_glint_pilot "$root/yale-olat/croppedyale.zip" "$root/yale-olat"
"$py" -m pytest tests -q
```

![Published lamp separation versus traced corneal ray separation](../work/semester-project/yale-olat/relative-angles.png)
