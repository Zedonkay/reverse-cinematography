# EyeNeRF scene reconstruction

The report presents this work as RQ5, novel-view scene rendering from corneal reflections. [Expanded SIGGRAPH report](../report/corneal-imaging-siggraph-report.pdf) · [Film comparison figure](film-comparison.png)

## Multi-frame replay on the authors’ data

The authors’ EyeNeRF implementation ran for 30,000 steps with 4,096 rays per step on their released capture 6. The fit used 10 photos and 20 masked observations. The RGB renders show coarse structure with substantial blur and streaking. Reference scene RGB and depth are unavailable for this capture, and the released train and test manifests contain the same observations. [Full RGB and estimated depth](capture-6-full.png) · [Matched 1,200-step pose and iris-texture pilots](capture-6-ablations.png) · [Run metadata](capture-6.json) · [Reproduction runbook](../../docs/EYENERF_REPRODUCTION.md)

## Binocular fits on film stills

Each fit uses two corneal masks from one exposure, approximate film intrinsics, and the authors’ radiance and iris-texture model. The roster fits run for 800 steps each and sample up to 512 rays per step. The index records each fit’s actual ray budget, eligibility, source credit, and output paths. Use `eye_boxes_xyxy` to mark the observed regions in the original still. The coordinates give the image-left and image-right mask bounds in original image pixels, with exclusive right and bottom edges.

Each rendered still has three virtual camera views. Use the `view-2` files for the center view. The RGB PNGs preserve renderer values and the index gives the 99th percentile across RGB channels on the 0–255 scale. The depth PNGs use one display interval per still and transparent pixels wherever accumulated opacity is below 0.5. Opacity is a prediction from the fitted field. The depth scales are approximate and the film examples have no reference measurements.

We rendered 18 of the 24 stills, with at least one fit for each of the 12 films. Five stills lack qualified binocular fits in the film gallery. The primary *A Clockwork Orange* still loses its left-eye mask after the authors’ erosion, and the backup supplies the film’s fit. The effective ray budget ranges from 41 to 512 per step.

Thirteen of the 18 center views have zero displayed depth pixels. The largest center-view coverage is 8.2% on *Apocalypse Now*. At 6,000 steps on that still, the 99th percentile of center-view RGB rises from 139 to 155 out of 255 and displayed depth coverage drops to 3.4%. *The Passion of Joan of Arc* shows a coarse grayscale pattern with zero displayed center depth. The *In the Mood for Love* center is nearly black. Disabling its iris texture brightens the render and leaves zero displayed depth in both runs. [Apocalypse Now center depth](film/apocalypse-now--primary/view-2-depth.png) · [Longer Apocalypse Now fit](film/diagnostics/longer-fit-check/apocalypse-now--primary/view-2-depth.png) · [Joan of Arc center RGB](film/the-passion-of-joan-of-arc--primary/view-2-rgb.png) · [Iris-texture check](film/diagnostics/no-texture-check/in-the-mood-for-love--primary/view-2-rgb.png)

- [Film index and available renders](film/index.json)
- [Complete private slideshow handoff with prepared panels](../../presentation-assets/reverse-cinematography-presentation-handoff.zip) · [Slideshow editing prompt](../../docs/SLIDESHOW_EDIT_PROMPT.md)
- [Original stills and recovered corneal RGB views for the class presentation](../../presentation-assets/reverse-cinematography-film-slide-assets.zip)
- [Existing film light-direction and HDR gallery](../demos/index.html)

Regenerate the report's film comparison with `python3 project-results/eyenerf/render_film_comparison.py` from the repository root.

## Continuous-shot pilot

We compare the middle frame with all 15 frames from a three-second shot in Germaine Dulac's *The Seashell and the Clergyman* (1928), beginning at 37:58 in the source scan. Both arms use 512 rays per step and the same virtual camera. At 800 steps the displayed depth area is 22.9% with one frame and 61.6% with 15 frames. At 2,400 steps the respective results are 20.9% and 68.6%. Both RGB renders remain blurry. At 2,400 steps, 92.2% of the sequence arm's displayed center depth is within 0.02 scene units of the camera. The shot has no measured reference depth. [Comparison figure](film-sequence/comparison.png) · [Pilot settings and panels](film-sequence/index.json) · [Film source](https://commons.wikimedia.org/wiki/File:The_Seashell_and_the_Clergyman_(1928).webm)
