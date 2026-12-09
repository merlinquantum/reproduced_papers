#!/bin/bash
# Run one config for several seeds on the Slurm cluster (one job = one sweep).
#
# Usage (from the repository root; add your site's partition with -p):
#   sbatch --cpus-per-task=10 --export=ALL,QCI_VENV=...,QCI_CONFIG=configs/hybrid_16q_original.json,\
# QCI_SEEDS=0-9,QCI_SWEEP_DIR=outdir/sweep_hybrid_16q_original,ALPS_CODE_COMMIT=<commit>,ALPS_CODE_DIRTY=1 \
#     papers/QNN_clinical_imputation/utils/slurm_run_seeds.sbatch
#
# `sbatch --export=NAME=value` splits on commas, so a seed list such as 0,2,3
# must not be given there: export QCI_SEEDS in the shell and use
# `--export=ALL` instead (ranges such as 0-9 are safe either way).
#
# ALPS_CODE_COMMIT / ALPS_CODE_DIRTY carry the Git state of the checkout the
# code was copied from; the cluster copy has no .git directory.
#SBATCH --job-name=qci_sweep
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --output=slurm_logs/%x_%j.out
set -euo pipefail

: "${QCI_VENV:?set QCI_VENV}"
: "${QCI_CONFIG:?set QCI_CONFIG (path relative to the paper folder)}"
: "${QCI_SEEDS:?set QCI_SEEDS, e.g. 0-9}"
: "${QCI_SWEEP_DIR:?set QCI_SWEEP_DIR (path relative to the paper folder)}"
: "${ALPS_CODE_COMMIT:?set ALPS_CODE_COMMIT to the source checkout commit}"
: "${ALPS_CODE_DIRTY:?set ALPS_CODE_DIRTY to 1 or 0}"

"$QCI_VENV/bin/python" papers/QNN_clinical_imputation/utils/run_seeds.py \
  --config "$QCI_CONFIG" --seeds "$QCI_SEEDS" \
  --workers "$SLURM_CPUS_PER_TASK" --threads-per-run 1 \
  --sweep-dir "$QCI_SWEEP_DIR"
