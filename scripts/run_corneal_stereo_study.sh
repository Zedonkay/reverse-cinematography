#!/usr/bin/env bash
set -euo pipefail

python=work/real-data-pilot/env/bin/python
source=work/corneal-source-scale
output=work/corneal-stereo-study
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1

case "${1:-}" in
  stage)
    for fold in 1 2 3 4 5; do
      "$python" -m scripts.corneal_stereo_data "$source" "$output" --fold "$fold"
    done
    ;;
  train)
    modes=(portrait portrait-independent portrait-simple-stereo portrait-epipolar portrait-epipolar-matched)
    for seed in 0 1; do
      for fold in 1 2 3 4 5; do
        while [[ ! -s "$output/stereo/fold-$fold/provenance.json" ]]; do
          systemctl --user is-active --quiet rc-corneal-stereo-stage.service || exit 1
          sleep 15
        done
        report="$output/runs/fold-$fold/seed-$seed/test-report.json"
        if [[ ! -s "$report" ]]; then
          "$python" -m scripts.corneal_source_scale_train "$output" --source "$source" \
            --fold "$fold" --seed "$seed" --epochs 36 --batch 64 --modes "${modes[@]}"
        fi
        "$python" -m scripts.corneal_stereo_report "$source" "$output"
      done
    done
    ;;
  *)
    echo "Usage: $0 {stage|train}" >&2
    exit 2
    ;;
esac
