#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/run_view_information.sh validate
bash scripts/run_view_information.sh development
bash scripts/run_view_information.sh freeze
bash scripts/run_view_information.sh evaluation
export PYTHONPATH=.linux-deps:.data-deps
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
/home/junchif/miniconda3/envs/learning3d/bin/python scripts/analyze_view_information.py
