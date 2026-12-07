#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
study_python=work/real-data-pilot/env/bin/python
scale=work/corneal-source-scale
pilot=work/corneal-source-sweep
study=work/corneal-paper-scale
mkdir -p "$study/logs" "$study/reports"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4

wait_for_training() {
    while systemctl --user is-active --quiet "$1"; do
        sleep 15
    done
}

run_weak_fill() {
    local seed=$1
    local fold result analysis
    local completed=()
    for fold in 1 2 3 4 5; do
        if [[ "$fold" == 2 && "$seed" == 0 ]]; then
            wait_for_training rc-paper-weak-fill-fold2.service
        fi
        result="$scale/runs/fold-$fold/seed-$seed/test-report.json"
        analysis="$study/reports/fold-$fold/seed-$seed"
        mkdir -p "$analysis"
        if [[ ! -s "$result" ]]; then
            "$study_python" -u -m scripts.corneal_source_scale_train "$scale" --fold "$fold" --seed "$seed" \
                2>&1 | tee -a "$study/logs/weak-fill-fold-$fold-seed-$seed.log"
        fi
        completed+=("$fold")
        "$study_python" -m scripts.corneal_source_scale_compare "$scale" "$pilot" \
            "$study/reports/weak-fill-seed-$seed.json" --folds "${completed[@]}" --seed "$seed"
        if [[ "$seed" == 0 ]]; then
            "$study_python" -m scripts.corneal_source_scale_ablation "$scale" \
                "$analysis/local-fill-interventions.json" --fold "$fold" --split test
            "$study_python" -m scripts.corneal_source_budget_audit "$scale" \
                "$analysis/fixed-budgets.json" --fold "$fold"
        fi
    done
}

case "${1:-}" in
    weak-fill)
        run_weak_fill 0
        run_weak_fill 1
        ;;
    cornea-only)
        completed=()
        folders=()
        for fold in 1 2 3 4 5; do
            if [[ "$fold" == 4 ]]; then
                wait_for_training rc-paper-cornea-only-fold4.service
            fi
            result="$scale/fill-distillation/fold-$fold/test-report.json"
            if [[ ! -s "$result" ]]; then
                "$study_python" -u -m scripts.corneal_fill_distillation "$scale" --fold "$fold" \
                    2>&1 | tee -a "$study/logs/cornea-only-fold-$fold.log"
            fi
            completed+=("$fold")
            folders+=("$scale/trials/fold-$fold")
            "$study_python" -m scripts.corneal_source_scale_compare "$scale" "$pilot" \
                "$study/reports/cornea-only.json" --cornea-only --folds "${completed[@]}"
        done
        "$study_python" -m scripts.corneal_source_scale_observability "$study/reports/optical-observability.json" \
            "${folders[@]}" --split test
        ;;
    *)
        printf 'Usage %s {weak-fill|cornea-only}\n' "$0" >&2
        exit 2
        ;;
esac
