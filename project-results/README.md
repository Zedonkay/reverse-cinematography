# Reverse Cinematography Project Results

This archive collects the evidence for when recovered corneal RGB helps predict lighting and scene structure. It includes the reported findings, the complete 72-arm FaceOLAT run inventory, saved test errors and training histories, portable model-output demos on 24 film stills, and the data and Python code behind the quantitative figures.

[Expanded SIGGRAPH report](report/corneal-imaging-siggraph-report.pdf) · [Evidence cutoff and run status](data/status.json) · [Scientific findings](FINDINGS.md) · [Film gallery](demos/index.html) · [File manifest](data/files.json)

## Start here

| Need | Destination |
| --- | --- |
| Read or edit the full paper | [SIGGRAPH report](report/corneal-imaging-siggraph-report.pdf) and [LaTeX source](report/paper.tex) |
| Compare portrait, recovered eyes, and fusion in both regimes | [Three-input score table](data/three-input-comparison.json) and [report results](report/corneal-imaging-siggraph-report.pdf) |
| Compare all FaceOLAT arms | [Run index](data/faceolat/run-index.json) and [per-arm scores, protocols, and histories](data/faceolat/) |
| Inspect the 18 supplemental FaceOLAT fits | [Ablation run ledger](data/faceolat/training-full/ablation-runs.json) and [control results](#full-local-reports-and-demonstrations) |
| Recompute paired test results | [First and expanded direct and mixed runs](data/faceolat/), [matched direction and HDR](data/faceolat/training-hdr/), [score file format](#data-formats) |
| Check the clean external transfer | [BecomingLit paired output for 20 exposures](data/becominglit/paired-transfer.json) |
| Inspect earlier experiments | [Experiment catalog](data/experiments/catalog.json) and [archived result records](data/experiments/) and [eyes-only follow-up](data/experiments/eyes-only-follow-up.json) |
| Compare film models on the same still | [Portable gallery](demos/index.html) and [per-still predictions](demos/predictions.json) |
| Inspect EyeNeRF reconstruction on a released sequence and film stills | [EyeNeRF RGB and estimated depth](eyenerf/README.md) |
| Update the private class slideshow | [Prepared asset bundle](../presentation-assets/reverse-cinematography-presentation-handoff.zip) and [editing prompt](../docs/SLIDESHOW_EDIT_PROMPT.md) |
| Rebuild a figure | [Figure source index](#figure-source-index) and [plotting script](figures/reproduce.py) |

Open the film gallery from a local checkout. The side-by-side view pairs portrait-only, eyes-only, and fused direction and HDR results by still in two rows, frozen DINOv3 and standalone DeiT. It retains portrait-only direction estimates on the five stills with no qualified binocular fit. HDR maps use the shared optical footprint and are available on the 19 qualified stills. The direction selector exposes every available checkpoint for each still and the earlier direction estimates. The HDR selector includes exposure previews and downloadable relative RGB with footprint alpha. The scene selector provides numeric depth and its support mask. Source credits link to the still providers. The saved estimates are qualitative. The gallery includes a source-credit link in place of the original film frame.

## Data formats

- Each FaceOLAT task has a `scores.json.gz` file. `rows[i]` describes the same scored observation across model arms, and `scores_by_arm[arm][metric][i]` holds its error. The exporter verifies row equality before writing. Angular errors are in degrees. Directions labeled `actual` are camera-frame unit vectors.
- The measured direct and mixed tasks report pooled primary-camera medians. Their paired gains are the mean of the per-person medians of trial differences. The matched HDR and direction tasks report pooled means. Their paired gains are means within people, then across people. A positive plotted gain favors the alternative arm.
- HDR map scores and probe scores are in the reported log space. The portable film radiance exports are floating-point relative linear RGB plus alpha, in row-major equirectangular order. Scene assets contain depth in meters and the model's displayed support. Missing depth is encoded as `null`.
- FaceOLAT and BecomingLit subject labels are replaced with archive-specific aliases. BecomingLit rows preserve paired errors, lamp, reference and predicted directions, traceable sample counts and numeric quality checks. Original capture filenames, frame numbers and tracking imagery are kept with the local materials.
- The historical catalog retains original scores, thresholds and units for each experiment. A catalog entry marked `missing` records an evidence pattern for which no staged file was found. A validation history or protocol for a partial run does not count as a held-out result.
- Most JSON files open directly. Use Python's standard `gzip.open(path, "rt")` and `json.load()` for compressed JSON.

## Reproduce the quantitative figures

From this directory, with Python 3.10+ and Matplotlib and NumPy installed:

```sh
python -m pip install matplotlib numpy
python figures/reproduce.py
python figures/report_figures.py
```

The plot script uses the included data only. Scores, plotted coordinates and intervals travel with the archive. The figure inputs are retained as numbers or arrays so they can also be inspected with other tools.

## Figure source index

| Figure or demonstration | Input data |
| --- | --- |
| [Camera effects](figures/camera.png) and [individual gains](figures/people.png) | [Expanded FaceOLAT paired error and uncertainty](data/figure_inputs/camera-and-people.json) |
| [Matched direction, map and probe gains](figures/matched.png) | [Matched HDR and direction paired comparisons](data/figure_inputs/matched-scores.json) |
| [Training convergence](figures/training.png) | [Per-epoch objectives and metrics](data/figure_inputs/training.json) |
| [BecomingLit transfer](figures/external.png) | [Five-person and 20-exposure paired predictions](data/figure_inputs/becominglit.json) |
| [Weak-fill recovery](figures/weakfill.png) | [Three held-out folds with fixed and matched false-alarm rates](data/figure_inputs/weak-fill.json) |
| [Native sampling and glint detection](figures/sampling.png) | [POLAR counts and EyeNeRF angular sensitivity](data/figure_inputs/sampling.json) |
| [Stereo matching](figures/stereo.png) | [POLAR correspondences, search ranks and camera measurements](data/figure_inputs/stereo.json) |
| [Depth ambiguity](figures/depth-ambiguity.png) | [First pair of synthetic test inputs, masks and metric depth](data/figure_inputs/depth-ambiguity-test-pair.json.gz) |
| [Held-out model HDR maps](figures/held-out-model-hdr.png) | [Six model estimates and their common evaluation footprint](data/figure_inputs/held-out-model-radiance.json.gz) |
| [Native EyeNeRF coverage](figures/eyenerf-coverage.png) | [Recorded capture coverage](data/figure_inputs/eyenerf-stereo-coverage.json) and [native resolution summary](data/figure_inputs/sampling.json) |
| EyeNeRF novel views from a [released sequence](eyenerf/capture-6-full.png) and [single film stills](eyenerf/film-comparison.png) | [Capture replay settings](eyenerf/capture-6.json) and [per-still renders](eyenerf/film/index.json) |
| [One-frame versus 15-frame EyeNeRF comparison](eyenerf/film-sequence/comparison.png) | [Matched shot protocol, metrics and center-view panels](eyenerf/film-sequence/index.json) |
| Film directions, [same-exposure HDR](figures/film-same-exposure-hdr.png) and [scene prediction](figures/film-scene-depth-modes.png) | [Prediction index and per-still assets](demos/) |
| Film contact sheets for all 24 stills ([part 1](figures/film-catalog-1.png), [part 2](figures/film-catalog-2.png)) | [HDR assets](demos/hdr/) and [depth and support assets](demos/scene/) |

## Full local reports and demonstrations

The eyes-only follow-up holds the test exposures fixed across portrait only, two independently reconstructed corneal RGB views only, and their fusion. The released gallery has 60 direction checkpoints, 12 HDR checkpoints, 1,190 direction estimates, and 228 HDR maps across 24 film stills. Its [workstation runner](../scripts/faceolat_parity.py) refreshes the per-arm scores, BecomingLit transfer test, and direction and HDR film galleries as checkpoints score.

The matched camera-space follow-up uses the same native eye samples, two eye streams, portrait and frozen encoder as angular fusion. Its scores use the original measured-lamp test rows. The sensitivity audits test the limbus prior, measured highlight directions, and the fraction of HDR energy represented by the rig. [FaceOLAT raw control](data/faceolat/training-full/raw-camera-control.json.gz) · [BecomingLit raw control](data/becominglit/raw-camera-control.json) · [Calibration audit](data/faceolat/training-full/limbus-prior-control.json.gz) · [Optical audit](data/faceolat/training-full/optical-limbus-prior.json.gz) · [HDR quartiles](data/faceolat/training-hdr/hdr-represented-energy-quartiles.json)

The measured-lamp follow-ups also repeat the frozen heads across seeds, hold whole sectors of lamps out of both training and validation, and compare ordered angular RGB with a fixed RGB shuffle and a constant-gray aperture. Results are paired on the same scored exposures and aggregate within people before comparing the arms. [Seed repeats](data/faceolat/training-full/representation-seeds.json.gz) · [Positive-azimuth holdout](data/faceolat/training-full/camera-lamp-sector-holdout.json.gz) · [Negative-azimuth holdout](data/faceolat/training-full/camera-lamp-negative-sector-holdout.json.gz) · [RGB shuffle](data/faceolat/training-full/angular-shuffle-control.json.gz) · [Aperture control](data/faceolat/training-full/angular-mask-control.json.gz)

The ablation run ledger records the seed, training protocol, per-epoch validation loss, selected epoch and held-out test summary for each of the 18 additional frozen fits. Its score pointers identify an archive filename and a sequence of JSON keys. The score arrays follow the expanded direct-task score rows, restricted to the primary camera where indicated. Calibration, optical, HDR energy, and cross-rig controls retain their linked result records above. On the workstation, `python3 project-results/tools/export_ablation_runs.py --shuffle-root PATH_TO_SEED_607_SHUFFLE_WORKSPACE` refreshes the ledger from the scored run directories and verifies that every local error matches the archived score. [Ablation run ledger](data/faceolat/training-full/ablation-runs.json)

The SIGGRAPH paper has nine main pages, one References page, and ten appendix pages. The main results include optical sampling, calibration, weak-fill, ordinary-portrait, and cross-rig controls alongside the core benchmarks. The limitations propose a high-resolution corneal sampling experiment. The appendices cover related work, supporting protocols, and figures, with links to the complete 72-arm scores and 24-still roster. To rebuild the PDF, run `python3 project-results/tools/export_siggraph.py --portable --expected 72` from the repository root with the ACM class dependencies installed. The build checks the page boundaries.

The workstation assembles its full media and report sources under the ignored `project-results/local/` directory. This contains the complete scientific report (PDF and Word), the full-media SIGGRAPH paper and editable LaTeX source, the film atlas and the direction, HDR and scene galleries, the POLAR catchlight figure and video, and the licensed optics and capture diagnostics used in the report. It also holds the full held-out reference HDR example, including its source-based reference array.

This directory contains result data and project-generated predictions. Gated dataset imagery, source HDR textures, trained weights, and intake records are kept on the workstation. The original film stills and recovered corneal views used for the class presentation are also in a separate bundle in this private repository. Keep the bundle and slides containing those stills private or limited to the class, and carry over each still’s source credit. Some source datasets require separate access to run training again. The readout and figures can be reproduced from the directory as published. Reproducing the trained weights requires the original staged bases and implementation revisions recorded in the protocols. [Class presentation bundle](../presentation-assets/reverse-cinematography-film-slide-assets.zip)

To refresh the archive from the original workstation environment:

```sh
work/real-data-pilot/env/bin/python project-results/tools/build_archive.py --local
```

Run the command above from the repository root to rebuild the base snapshot from workstation artifacts. To promote the completed parity runs, use `python project-results/tools/update_eyes_only.py PATH_TO_FOLLOW_UP` on the follow-up output directory, regenerate the portable figures and copy the updated report figures into `report/figures/`. Run `python project-results/tools/export_siggraph.py --portable --expected 72` to rebuild the checked-in edition and manifest, and `python project-results/tools/verify_archive.py` to verify the archive. Git history identifies each snapshot.
