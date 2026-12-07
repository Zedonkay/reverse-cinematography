#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
study=work/corneal-paper-scale
scale=work/corneal-source-scale
study_python=work/real-data-pilot/env/bin/python
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4

wait_for_file() {
    while [[ ! -s "$1" ]]; do
        if ! systemctl --user is-active --quiet "$2"; then
            printf 'Missing %s after %s stopped\n' "$1" "$2" >&2
            return 1
        fi
        sleep 20
    done
}

case "${1:-}" in
    reliability)
        completed=()
        for fold in 1 2 3 4 5; do
            wait_for_file "$scale/runs/fold-$fold/seed-0/test-report.json" rc-paper-weak-fill.service
            completed+=("$fold")
            "$study_python" -m scripts.corneal_source_reliability_gate "$scale" "$study/reports/reliability-gate.json" \
                --folds "${completed[@]}"
        done
        ;;
    calibrated)
        data="$study/calibrated"
        while systemctl --user is-active --quiet rc-paper-layouts-outdoor.service; do
            sleep 20
        done
        completed=()
        for fold in 1 2 3 4 5; do
            for arm in shared-pose personal-pose; do
                wait_for_file "$data/$arm/trials/fold-$fold/provenance.json" rc-paper-calibrated-data.service
                if [[ ! -s "$data/$arm/runs/fold-$fold/seed-0/test-report.json" ]]; then
                    "$study_python" -u -m scripts.corneal_source_scale_train "$data/$arm" --fold "$fold" \
                        --modes portrait-rays rays 2>&1 | tee -a "$study/logs/calibrated-$arm-fold-$fold.log"
                fi
            done
            completed+=("$fold")
            "$study_python" -m scripts.corneal_source_calibrated_data "$scale" "$data" \
                --folds "${completed[@]}" --report "$study/reports/retrained-calibration.json"
        done
        ;;
    *)
        printf 'Usage %s {reliability|calibrated}\n' "$0" >&2
        exit 2
        ;;
esac
