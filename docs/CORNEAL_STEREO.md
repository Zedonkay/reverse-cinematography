# When two recovered corneal images help

The primary question is whether a portrait lighting model gains from the two recovered RGB scene images, and how much of that gain comes from epipolar alignment and correspondence. The capture study independently checks whether the geometry actually narrows the search for a shared scene feature. [Nishino and Nayar, *Corneal Imaging System: Environment from Eyes*](https://cave.cs.columbia.edu/Statics/publications/pdfs/Nishino_IJCV06.pdf)

The [expanded study](CORNEAL_EXPANDED_STUDY.md) uses an effective batch of 256 for joint RGB lighting estimation and adds metric geometry and novel-view prediction.

## From a two-eye photograph to scene images

1. Fit a projected limbus ellipse for each eye. Use its major radius and calibrated or estimated camera intrinsics for depth, and its aspect ratio and axes for tilt. The published box reproduction uses manually marked limbus arcs and signs. The archive and POLAR runs use a fixed camera-facing prior to choose between the two signs. The same calibration and measured aperture are used by every image-based arm.
2. Intersect each accepted native camera pixel with the front ellipsoidal cornea. Reflect about the surface normal and rasterize original RGB along the resulting world-facing direction. Save the spherical panorama and the perspective view within 45° of the optical axis. Each image includes a measured-support mask. The recovered RGB includes iris texture and the capture's exposure response. [Native extraction and example](../work/corneal-stereo-study/eyenerf/recovered-stereo-example.png)
3. Construct the paper's epipolar plane from the two limbus centers and the anchor pixel's corneal surface point. Intersect it with the other ellipsoidal cornea and project the two branches back to its source pixels. Resample the two recovered views on a grid where each row indexes that same plane. The Eq. 20 construction approximates each small viewpoint locus by the limbus center. [Geometry implementation](../reverse_cinematography/corneal_stereo.py)
4. The paper manually matches corners along the curves. The box check uses marks made on the published input crop. The training experiment automates this step with a masked, normalized patch similarity along epipolar rows and checks that the reverse match returns to within one cell. For triangulation, find the closest points on the two actual reflected rays and record their midpoint and separation. [Capture reproduction](../scripts/corneal_stereo_capture.py)

The extraction ran on all 55 staged two-eye EyeNeRF photographs at 5,472 × 3,080. The median epipolar raster overlap was 49.6% of all raster cells at 128 × 128. This measures joint observed support. The archive lacks surveyed depths for the recovered scene features. [Capture manifest and per-image coverage](../work/corneal-stereo-study/eyenerf/captures.json) · [EyeNeRF project](https://github.com/HadiZayer/eyenerf)

The box reproduction uses the published 625-pixel-wide figure because the original calibration and native photo are unavailable in the staged material. The assumed focal length is 3,500 publication pixels with a sensitivity check at 2,400 and 4,800 pixels. The median marked corner missed the computed curve by 3.4 pixels, compared with 2.0 pixels for raw source rows. The closest reflected rays missed by a median of 43.6 mm under the nominal focal assumption, so the result provides weak depth evidence. Analytic point targets with known camera and cornea geometry verify exact-ray triangulation separately. [Published-figure reconstruction](../work/corneal-stereo-study/figure19/figure19-recovery.png) · [Corner measurements](../work/corneal-stereo-study/figure19/box.json)

## Measured binocular correspondence

The ten-person POLAR audit has 288 traceable pairs where the same physical lamp was detected in both eyes. Each detection was scored in both directions against the other detected lights for that person. Median miss was 0.70 native pixels for paper curves and 2.20 pixels for raw image rows. A two-pixel curve shortlist retained 83.2% of true detections and a median 27.3% of candidate positions.

Ranking by projected direction alone placed 76.7% of true glints in the top three. Promoting the candidates inside the epipolar shortlist before using the same direction ranking raised this to 82.6%. It helped six people and reduced top-three accuracy for four. A two-way split by lamp identity used one half to choose whether to apply the gate, requiring 80% calibration recall, and scored the other half. The subject-average gain was +7.7 points with a grouped 95% interval of −2.9 to +21.1 points. The measured benefit is candidate restriction. The effect of explicitly matched RGB on portrait lighting recovery is a separate test. [All measurements and per-person scores](../work/corneal-stereo-study/measured-correspondence.json)

## Matched paper-scale lighting experiment

| Model input | What it measures |
|---|---|
| Portrait | Base lighting estimator with the eyes visible in the portrait |
| Portrait + independent RGB views | Increment from the two recovered spherical images |
| Portrait + simple stereo RGB | Increment from placing both views on a shared plane at 1 m, using the limbus centers as pinhole viewpoints |
| Portrait + epipolar RGB | Increment from using the paper's corneal epipolar coordinates |
| Portrait + epipolar RGB and matched pixels | Increment from correspondence within the epipolar rows |

All four image arms use the same eye encoder, RGB from the same native pixels, fixed 32 × 32 rasters, and per-eye support masks. The correspondence arm retains both original raster inputs and supplies the matched right-eye RGB and confidence in the four remaining channels. The other three image arms have those channels set to zero. Measured POLAR relighting exposures are remixed in linear space. The experiment reuses the frozen key/fill targets, panorama split, and person split from the longest source-recovery study. [RGB data stage](../scripts/corneal_stereo_data.py) · [Frozen source protocol](CORNEAL_SOURCE_RECOVERY.md#longer-training-and-directional-decoding)

The schedule uses 65,916 training renders per fold, 36 epochs and 37,080 updates per model, across five folds and two seeds. People, panorama groups, and key-center families are disjoint within each fold. The 8,910 held-out test renders across five folds are derived from ten measured people, with some panorama groups recurring across folds. The primary metric requires both emitters within 15°. The fill confidence threshold is set on development no-fill cases. The report pairs arms on exactly the same trials and gives per-person effects, grouped intervals, and a correspondence-coverage comparison using a threshold fixed on development cases. [Run and training log](../work/corneal-stereo-study/train.log) · [Report implementation](../scripts/corneal_stereo_report.py)
