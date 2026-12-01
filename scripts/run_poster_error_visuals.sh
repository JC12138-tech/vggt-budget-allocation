#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.linux-deps:.data-deps
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
exec /home/junchif/miniconda3/envs/learning3d/bin/python scripts/build_poster_error_visuals.py
