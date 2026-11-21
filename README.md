# Reverse Cinematography

This course project tests whether an explicit corneal reflection measurement improves SPLiT's frozen portrait-lighting estimate. The main comparison uses matched heads, held-out people and lighting families, and identical fit-eligible portraits.

- [Scientific protocol](PROJECT_PLAN.md)
- [Data formats and full runbook](docs/WORKFLOW.md)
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
