#!/bin/bash
# Build the paper's virtual environment inside a Slurm job and run the checks
# that must pass before any sweep is submitted: tests, the smoke config, and the
# logging validator when QKB_VALIDATOR points at it.
#
# Put QKB_VENV on a local disk of the compute node: on a slow network file
# system the install of tens of thousands of small files can take hours.
# Optional: QKB_TORCH_INDEX_URL (wheel index for torch), QKB_TORCH_VERSION
# (exact torch version from that index, kept through the requirements install,
# e.g. 2.12.1+cu126 for a node whose driver supports CUDA 12 only),
# QKB_VALIDATOR.
#
# Submit from the repository root on the cluster:
#   QKB_BASE_PYTHON=<python3.12 interpreter> QKB_VENV=<venv directory> \
#     sbatch --export=ALL papers/quantum_kernel_benchmark/utils/slurm_build_env.sbatch
# Add --partition=<name> (and --account) as your cluster requires.
#SBATCH --job-name=qkb-env
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x-%j.out

set -euo pipefail
# The cluster copy has no .git: the submitter passes the commit of the copied code.
: "${ALPS_CODE_COMMIT:?set ALPS_CODE_COMMIT to the commit of the copied code}"
: "${ALPS_CODE_DIRTY:?set ALPS_CODE_DIRTY to 1 if the copy has uncommitted changes, else 0}"
: "${QKB_BASE_PYTHON:?set QKB_BASE_PYTHON to a Python >= 3.10 interpreter}"
: "${QKB_VENV:?set QKB_VENV to the directory of the virtual environment}"

REPO_ROOT="$SLURM_SUBMIT_DIR"
PAPER_DIR="$REPO_ROOT/papers/quantum_kernel_benchmark"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"

if [ ! -x "$QKB_VENV/bin/python" ]; then
    "$QKB_BASE_PYTHON" -m venv "$QKB_VENV"
fi
"$QKB_VENV/bin/python" -m pip install --upgrade pip
requirement_options=()
if [ -n "${QKB_TORCH_INDEX_URL:-}" ]; then
    # For example https://download.pytorch.org/whl/cpu for a CPU-only build.
    torch_requirement="torch"
    if [ -n "${QKB_TORCH_VERSION:-}" ]; then
        torch_requirement="torch==$QKB_TORCH_VERSION"
        # Without the constraint, resolving the other requirements replaced the
        # index build by the default PyPI (CUDA 13) build on 2026-11-19.
        constraints_file="$(mktemp)"
        echo "$torch_requirement" > "$constraints_file"
        requirement_options+=(--constraint "$constraints_file" --extra-index-url "$QKB_TORCH_INDEX_URL")
    fi
    "$QKB_VENV/bin/python" -m pip install "$torch_requirement" --index-url "$QKB_TORCH_INDEX_URL"
fi
"$QKB_VENV/bin/python" -m pip install -r "$PAPER_DIR/requirements.txt" "${requirement_options[@]}"
"$QKB_VENV/bin/python" -m pip freeze > "$QKB_VENV/pip_freeze.txt"

"$QKB_VENV/bin/python" - <<PY
import platform, torch, sklearn, squlearn, qiskit, optuna, numpy
print("python", platform.python_version())
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("numpy", numpy.__version__, "sklearn", sklearn.__version__)
print("squlearn", squlearn.__version__, "qiskit", qiskit.__version__)
print("optuna", optuna.__version__)
PY

cd "$PAPER_DIR"
"$QKB_VENV/bin/python" -m pytest -q --basetemp="$(mktemp -d)/pytest"

SMOKE_OUT="$PAPER_DIR/outdir/cluster_smoke_$SLURM_JOB_ID"
"$QKB_VENV/bin/python" ../../implementation.py --config configs/defaults.json --outdir "$SMOKE_OUT"
if [ -n "${QKB_VALIDATOR:-}" ]; then
    SMOKE_RUN="$(ls -d "$SMOKE_OUT"/run_* | head -n 1)"
    "$QKB_VENV/bin/python" "$QKB_VALIDATOR" --run-dir "$SMOKE_RUN" \
        --require-training --require-evaluation
fi
echo "ENV_BUILD_AND_SMOKE_OK"
