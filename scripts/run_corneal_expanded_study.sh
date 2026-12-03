#!/usr/bin/env bash
set -euo pipefail

python=work/real-data-pilot/env/bin/python
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1

case "${1:-}" in
  lighting)
    for seed in 0 1; do
      for fold in 1 2 3 4 5; do
        if [[ ! -s "work/corneal-lighting-joint/runs/fold-$fold/seed-$seed/test-report.json" ]]; then
          "$python" -m scripts.corneal_lighting_joint work/corneal-source-scale work/corneal-stereo-study \
            work/corneal-lighting-joint --fold "$fold" --seed "$seed" --micro 32 --epochs 48
        fi
      done
    done
    ;;
  geometry)
    root=work/corneal-geometry-study
    while [[ ! -s "$root/dataset/provenance.json" ]]; do
      systemctl --user is-active --quiet rc-corneal-geometry-stage.service || exit 1
      sleep 10
    done
    if [[ ! -s "$root/physics-baselines.json" ]]; then
      "$python" -m scripts.corneal_geometry_train "$root" --physics-only --device cuda --micro 32
    fi
    for seed in 0 1; do
      if [[ ! -s "$root/runs/seed-$seed-batch-256/test-report.json" ]]; then
        "$python" -m scripts.corneal_geometry_train "$root" --epochs 48 --batch 256 --micro 16 --seed "$seed"
      fi
    done
    ;;
  *)
    echo "Usage: $0 {lighting|geometry}" >&2
    exit 2
    ;;
esac
