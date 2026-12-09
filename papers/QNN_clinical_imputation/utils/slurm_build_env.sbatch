#!/bin/bash
# Build the paper's virtual environment on the Slurm cluster and run the tests.
#
# Usage (from the repository root; add your site's partition with -p):
#   sbatch --export=ALL,QCI_VENV=$HOME/venvs/QNN_clinical_imputation,QCI_BASE_PYTHON=<python3.12>,ALPS_CODE_COMMIT=<commit>,ALPS_CODE_DIRTY=1 \
#     papers/QNN_clinical_imputation/utils/slurm_build_env.sbatch
#SBATCH --job-name=qci_env
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm_logs/%x_%j.out
set -euo pipefail

: "${QCI_VENV:?set QCI_VENV to the venv path on local disk}"
: "${QCI_BASE_PYTHON:?set QCI_BASE_PYTHON to a Python >= 3.12 interpreter}"
# The cluster copy has no .git directory; runs (and therefore the tests) take
# the code state from these variables.
: "${ALPS_CODE_COMMIT:?set ALPS_CODE_COMMIT to the source checkout commit}"
: "${ALPS_CODE_DIRTY:?set ALPS_CODE_DIRTY to 1 or 0}"
PAPER_DIR="papers/QNN_clinical_imputation"

"$QCI_BASE_PYTHON" -m venv "$QCI_VENV"
"$QCI_VENV/bin/python" -m pip install --upgrade pip
# CPU-only torch first, so the requirements file does not pull the CUDA build
# from PyPI: the experiments use the O(n log n) simulator and need no GPU.
TORCH_PIN="$(grep -E '^torch==' "$PAPER_DIR/requirements.txt")"
"$QCI_VENV/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cpu "$TORCH_PIN"
"$QCI_VENV/bin/python" -m pip install -r "$PAPER_DIR/requirements.txt"
"$QCI_VENV/bin/python" -m pip freeze > "$PAPER_DIR/outdir/remote_env_freeze.txt"

cd "$PAPER_DIR"
"$QCI_VENV/bin/python" -m pytest -q -p no:cacheprovider --basetemp "${SLURM_TMPDIR:-/tmp}/qci_pytest_$SLURM_JOB_ID"
