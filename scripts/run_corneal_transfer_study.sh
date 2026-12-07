#!/usr/bin/env bash
set -euo pipefail

python=work/real-data-pilot/env/bin/python
output=work/corneal-transfer-study
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1

pair() {
  local task="$1" mode="$2" fold="$3" seed="$4" micro="$5"
  if [[ ! -s "$output/$task/$mode/fold-$fold/seed-$seed/test-report.json" ]]; then
    "$python" -m scripts.corneal_transfer_train "$task" "$mode" "$output" \
      --fold "$fold" --seed "$seed" --micro "$micro" --epochs 48
  fi
  "$python" -m scripts.corneal_transfer_report "$output"
}

case "${1:-}" in
  lighting)
    for seed in 0 1; do
      for fold in 1 2 3 4 5; do
        for mode in portrait-all portrait images portrait-all-misaligned; do
          pair joint "$mode" "$fold" "$seed" 32
        done
        for mode in portrait-epipolar-matched portrait portrait-independent portrait-simple-stereo portrait-epipolar; do
          pair stereo "$mode" "$fold" "$seed" 32
        done
      done
    done
    ;;
  geometry)
    for seed in 0 1; do
      for mode in all left independent simple epipolar all-calibration-aug; do
        pair geometry "$mode" 1 "$seed" 16
      done
    done
    ;;
  ambiguity)
    data=work/corneal-depth-ambiguity
    while [[ ! -s "$data/dataset/provenance.json" ]]; do
      systemctl --user is-active --quiet rc-corneal-ambiguity-stage.service || exit 1
      sleep 10
    done
    for seed in 0 1; do
      for mode in all left; do
        run="$data/runs/geometry/$mode/fold-1/seed-$seed"
        if [[ ! -s "$run/test-report.json" ]]; then
          "$python" -m scripts.corneal_transfer_train geometry "$mode" "$data/runs" \
            --geometry "$data" --seed "$seed" --micro 16 --epochs 48
        fi
        if [[ ! -s "$run/depth-order-report.json" ]]; then
          "$python" -m scripts.corneal_depth_ambiguity "$data" --run "$run"
        fi
      done
    done
    ;;
  *)
    echo "Usage: $0 {lighting|geometry|ambiguity}" >&2
    exit 2
    ;;
esac
