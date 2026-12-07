#!/bin/bash
# Pack a venv and its base Python into one tar on shared storage, so a job on a
# node without the venv on local disk can unpack it (QKB_ENV_BUNDLE in
# utils/slurm_run_shards.sbatch). A venv on the cluster NFS itself is unusable
# (about 0.5 s per small file), one large tar is fine.
#
# Required:
#   QKB_VENV         venv directory on this node's local disk
#   QKB_ENV_BUNDLE   output tar path on shared storage (replaced atomically)
# The base Python is the prefix named by the venv's pyvenv.cfg; its own
# site-packages and conda package cache are left out (the venv does not use
# system site-packages).
#
# Example:
#   QKB_VENV=<node-local disk>/venvs/quantum_kernel_benchmark \
#   QKB_ENV_BUNDLE=<shared storage>/envs/qkb_portable.tar \
#     sbatch --export=ALL papers/quantum_kernel_benchmark/utils/slurm_pack_env.sbatch
# Add --partition=<name> (and --account) as your cluster requires.
#SBATCH --job-name=qkb-pack-env
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/%x-%j.out

set -euo pipefail
: "${QKB_VENV:?set QKB_VENV to the venv directory}"
: "${QKB_ENV_BUNDLE:?set QKB_ENV_BUNDLE to the output tar path}"

grep -q '^include-system-site-packages = false' "$QKB_VENV/pyvenv.cfg"
base_python="$(sed -n 's/^executable = //p' "$QKB_VENV/pyvenv.cfg")"
base_prefix="$(dirname "$(dirname "$base_python")")"
base_name="$(basename "$base_prefix")"
python_version="$(basename "$base_python")"
mkdir -p "$(dirname "$QKB_ENV_BUNDLE")"
started=$(date +%s)
tar -cf "$QKB_ENV_BUNDLE.partial" \
    --exclude="$base_name/lib/$python_version/site-packages" \
    --exclude="$base_name/pkgs" \
    -C "$(dirname "$base_prefix")" "$base_name" \
    -C "$(dirname "$QKB_VENV")" "$(basename "$QKB_VENV")"
mv "$QKB_ENV_BUNDLE.partial" "$QKB_ENV_BUNDLE"
echo "ENV_BUNDLE_WRITTEN | bundle=$QKB_ENV_BUNDLE | bytes=$(stat -c %s "$QKB_ENV_BUNDLE") | base=$base_prefix | venv=$QKB_VENV | seconds=$(($(date +%s) - started))"
