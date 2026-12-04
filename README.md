# Reverse Cinematography

This course project tests when images recovered from eye reflections improve lighting estimation and what they reveal about scene structure. The imaging pipeline fits each cornea, back-projects native eye pixels into RGB scene views, and uses corneal epipolar curves to align the two eyes. POLAR supplies measured two-eye correspondences and lighting targets. An EyeNeRF replay demonstrates novel-view scene rendering from a sequence of corneal reflections, with a separate test on single film stills.

- [Project results, expanded SIGGRAPH report, and portable demos](project-results/README.md)
- [Recovered corneal images and paper-scale stereo ablation](docs/CORNEAL_STEREO.md)
- [Joint lighting, metric depth, and novel-view recovery](docs/CORNEAL_EXPANDED_STUDY.md)
- [High-resolution lighting and geometry with ViTs](docs/CORNEAL_HIGH_RESOLUTION.md)
- [Frozen lighting model versus a standalone ViT](docs/CORNEAL_LIGHTING_VIT.md)
- [Pretrained versus scratch comparisons and held-out gain analysis](docs/CORNEAL_TRANSFER_STUDY.md)
- [One-week semester project and measured findings](docs/SEMESTER_PROJECT.md)
- [Key width, weak-source training experiments, and independent studio test](docs/CORNEAL_SOURCE_RECOVERY.md)
- [Confidence-gated results and public OLAT alternatives](docs/GLINT_FUSION.md)
- [Expanded Yale and USC experiments](docs/PUBLIC_LIGHT_STAGE.md)
- [Matched pretrained and scratch probes, larger portrait datasets](docs/RAY_TRAINING_STUDY.md)
- [DINOv3 and scratch across three lighting inputs](docs/DINOV3_LIGHTING_ESTIMATION.md)
- [Calibrated dataset selection and native-resolution corneal rays](docs/CORNEAL_CALIBRATION.md)
- [Original paper training recipes and asset audit](docs/PAPER_REPRODUCTION.md)
- [20-minute talk with speaker notes and demo](docs/TALK_20_MIN.md)
- [POLAR benchmark, scratch models and release access](docs/POLAR_STUDY.md)
- [Scientific protocol](PROJECT_PLAN.md)
- [Data formats and full runbook](docs/WORKFLOW.md)
- [Measured SPLiT data qualification](docs/SPLIT_DATA_QUALIFICATION.md)
- [Verification and audit evidence](docs/AUDIT.md)

## Reproduce the CPU smoke

```bash
python -m pip install -e '.[ingest,report,test]'
python -m pytest -q
python -m reverse_cinematography smoke work/smoke
python -m reverse_cinematography optics-pilot work/smoke work/smoke/fixture-inputs/fit.json
python -m reverse_cinematography plot work/smoke/training/test-report.json work/smoke/plots
```

The smoke renders synthetic OLAT data, preserves native eye crops, fits the limbus, reprojects measured pixels, trains all three heads, and scores held-out pairs. It uses one CPU seed, two epochs, and an analytic stand-in for indoor SPLiT. Run the same commands again to exercise output reuse. The fixture scores only verify that the experiment can run.

## Run the study

```bash
python -m reverse_cinematography render work/study data/study.json data/take/take.json
python -m reverse_cinematography prepare work/study data/fit.json --split-repo vendor/split
python -m reverse_cinematography train work/study data/study.json runs/study --device cuda
python -m reverse_cinematography evaluate work/study data/study.json runs/study data/metrics.json --split val --device cuda
python -m reverse_cinematography evaluate work/study data/study.json runs/study data/metrics.json --split test --device cuda
python -m reverse_cinematography plot runs/study/test-report.json runs/study/plots
```

Repeat `render` once per selected frontal take and prepare all planned portraits before their split is evaluated. Use development images to freeze fit and metric settings before test scoring. Keep inputs and generated products in the ignored directories above or on the study drive. Use the same workspace root when enforcing a shared disk budget.
