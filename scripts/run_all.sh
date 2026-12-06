#!/usr/bin/env bash
# Full rebuild: numbers -> figures -> paper. CPU only (~15-25 min on 4-8 cores).
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1
python scripts/compute.py
python scripts/make_figures.py
bash scripts/build_paper.sh
