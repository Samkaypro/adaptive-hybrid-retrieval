#!/bin/bash

set -euo pipefail

if [[ "${CONDA_DEFAULT_ENV:-}" != "pyserini" || -z "${CONDA_PREFIX:-}" ]]; then
    echo 'Activate the pyserini environment: conda activate pyserini' >&2
    exit 1
fi

HERE="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$HERE/.." && pwd)"

ROOT="${1:-${PYSERINI_ROOT:-$PROJECT_ROOT/../pyserini}}"
OUTPUT="${2:-$PROJECT_ROOT/results/$(date +%Y%m%d-%H%M%S)}"

PYTHON="$CONDA_PREFIX/bin/python"

"$PYTHON" --version
java -version

"$PYTHON" "$PROJECT_ROOT/experiments/experiment.py" --self-test

"$PYTHON" -u "$PROJECT_ROOT/experiments/experiment.py" --pyserini-root "$ROOT" --output "$OUTPUT"
