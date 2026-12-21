#!/usr/bin/env bash
# Offline reproduction using an existing frozen input directory.
set -euo pipefail

if [[ "$#" -ne 2 ]]; then
    printf 'Usage: %s FROZEN_INPUT_DIRECTORY NEW_OUTPUT_DIRECTORY\n' "$0" >&2
    exit 2
fi

repository=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
inputs=$(realpath -- "$1")
output=$(realpath -m -- "$2")
python_bin=${BTC_SELECT_PYTHON:-"$repository/engine/.venv/bin/python"}

# mkdir refuses an existing output directory, preserving previous experiments.
mkdir -- "$output"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2

"$python_bin" "$repository/scripts/research-ma-risk.py" \
    --data "$inputs/trades.feather" \
    --config "$repository/examples/ma-risk-4h.json" \
    --output "$output/study" 2>&1 | tee "$output/study.log"
"$python_bin" "$repository/scripts/analyze-ma-risk.py" "$output/study" \
    2>&1 | tee "$output/analysis.log"
"$python_bin" "$repository/scripts/audit-ma-risk.py" "$output/study" \
    --data "$inputs/trades.feather" 2>&1 | tee "$output/audit.log"
"$python_bin" "$repository/scripts/stress-ma-risk.py" \
    --inputs "$inputs" --study "$output/study" --output "$output/stress" \
    2>&1 | tee "$output/stress.log"
"$python_bin" "$repository/scripts/chart-ma-risk.py" "$output/study" \
    --output "$output/overview.html" 2>&1 | tee "$output/chart.log"
printf 'Completed offline research in %s\n' "$output"
