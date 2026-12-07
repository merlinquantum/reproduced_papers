#!/bin/bash
# Run one sweep (utils/run_shards.py) inside a single Slurm allocation.
# One worker process per allocated CPU (or QKB_WORKERS), one thread per worker.
#
# Submit from the repository root on the cluster, for example (shard mode):
#   QKB_VENV=<venv directory> QKB_CONFIG=configs/performance_grid_original.json \
#   QKB_SWEEP_DIR=outdir/<sweep name> QKB_SHARD_COUNT=480 QKB_SEED_OFFSET=0 \
#     sbatch --export=ALL --cpus-per-task=48 --mem=96G \
#     papers/quantum_kernel_benchmark/utils/slurm_run_shards.sbatch
# Add --partition=<name> (and --account, --time) as your cluster requires.
#
# Queue mode (several jobs share one study list): set QKB_CLAIMS_DIR instead of
# QKB_SHARD_COUNT; every job that uses the same claims directory takes studies
# from the same list without repeating any (lib/work_sharing.py).
#
# Optional:
#   QKB_N_TRIALS        overrides hpo.n_trials
#   QKB_SHARDS          shard mode: space-separated shard indices to run
#   QKB_WORKERS         worker processes (default: allocated CPUs)
#   QKB_DEVICES         space-separated devices, e.g. "cuda:0" (default: cpu).
#                       With a cuda device the job first runs
#                       utils/check_device_equivalence.py and stops if it fails.
#   QKB_STUDY_ORDER     index | cost_ascending | cost_descending
#   QKB_MIN_FEATURES / QKB_MAX_FEATURES   dataset-width (= qubit) window
#   QKB_SKIP_STUDIES_IN space-separated earlier sweep directories (relative to
#                       the paper folder) whose finished studies are skipped
#   QKB_ENV_BUNDLE      tar of a base Python and a venv on shared storage
#                       (utils/slurm_pack_env.sbatch), for nodes that do not
#                       have the venv on local disk. It is extracted once per
#                       node into QKB_NODE_ENV_DIR (default /tmp/qkb_<user>_env)
#                       and QKB_VENV is then the venv's directory name inside the
#                       bundle. Changing the bundle file re-extracts it, which
#                       breaks jobs of the same user still running on that node.
#SBATCH --job-name=qkb-sweep
#SBATCH --output=slurm_logs/%x-%j.out

set -euo pipefail
# The cluster copy has no .git: the submitter passes the commit of the copied code.
: "${ALPS_CODE_COMMIT:?set ALPS_CODE_COMMIT to the commit of the copied code}"
: "${ALPS_CODE_DIRTY:?set ALPS_CODE_DIRTY to 1 if the copy has uncommitted changes, else 0}"
: "${QKB_VENV:?set QKB_VENV to the directory of the virtual environment}"
: "${QKB_CONFIG:?set QKB_CONFIG to a config path relative to the paper folder}"
: "${QKB_SWEEP_DIR:?set QKB_SWEEP_DIR to a new directory relative to the paper folder}"
: "${QKB_SEED_OFFSET:?set QKB_SEED_OFFSET}"
if [ -z "${QKB_CLAIMS_DIR:-}" ]; then
    : "${QKB_SHARD_COUNT:?set QKB_SHARD_COUNT (shard mode) or QKB_CLAIMS_DIR (queue mode)}"
fi

PAPER_DIR="$SLURM_SUBMIT_DIR/papers/quantum_kernel_benchmark"
cd "$PAPER_DIR"

# Some GPU nodes have no home directory for the user; matplotlib and perceval
# then warn on every import, so give them a node-local one.
if [ ! -w "${HOME:-/nonexistent}" ]; then
    export HOME="/tmp/qkb_$(id -un)_home"
    mkdir -p "$HOME"
fi

if [ -n "${QKB_ENV_BUNDLE:-}" ]; then
    node_env_dir="${QKB_NODE_ENV_DIR:-/tmp/qkb_$(id -un)_env}"
    mkdir -p "$node_env_dir"
    # One extraction per node and bundle version; concurrent jobs wait on the lock.
    (
        flock 9
        stamp="$node_env_dir/.bundle_$(stat -c %Y-%s "$QKB_ENV_BUNDLE")"
        if [ -e "$stamp" ]; then
            echo "NODE_ENV_REUSED | dir=$node_env_dir"
        else
            find "$node_env_dir" -mindepth 1 -maxdepth 1 ! -name .lock -exec rm -rf {} +
            started=$(date +%s)
            tar -xf "$QKB_ENV_BUNDLE" -C "$node_env_dir"
            venv_dir="$node_env_dir/$QKB_VENV"
            # The venv points at its base interpreter by absolute path; repoint it.
            base_python="$(sed -n 's/^executable = //p' "$venv_dir/pyvenv.cfg")"
            base_dir="$node_env_dir/$(basename "$(dirname "$(dirname "$base_python")")")"
            python_name="$(basename "$base_python")"
            ln -sfn "$base_dir/bin/$python_name" "$venv_dir/bin/$python_name"
            sed -i -e "s#^home = .*#home = $base_dir/bin#" \
                -e "s#^executable = .*#executable = $base_dir/bin/$python_name#" \
                "$venv_dir/pyvenv.cfg"
            touch "$stamp"
            echo "NODE_ENV_EXTRACTED | dir=$node_env_dir | seconds=$(($(date +%s) - started))"
        fi
    ) 9>"$node_env_dir/.lock"
    QKB_VENV="$node_env_dir/$QKB_VENV"
fi
PYTHON="$QKB_VENV/bin/python"
"$PYTHON" -c "import sys, torch; print('PYTHON_READY |', sys.executable, '| torch', torch.__version__)"

# Slurm may requeue the job (node event, administrator action). run_shards.py
# refuses an existing sweep directory, so a restarted job writes to
# "<sweep dir>_restart<N>" and skips every study that an earlier directory of
# this sweep finished. In shard mode, shards with a COMPLETED run are not
# started again at all. Summaries read all directories together.
restart_count="${SLURM_RESTART_COUNT:-0}"
sweep_dir="$QKB_SWEEP_DIR"
shards="${QKB_SHARDS:-}"
skip_dirs="${QKB_SKIP_STUDIES_IN:-}"
if [ "$restart_count" -gt 0 ]; then
    sweep_dir="${QKB_SWEEP_DIR}_restart${restart_count}"
    for earlier in "$QKB_SWEEP_DIR" "$QKB_SWEEP_DIR"_restart*; do
        if [ -d "$earlier" ] && [ "$earlier" != "$sweep_dir" ]; then
            skip_dirs+=" $earlier"
        fi
    done
    if [ -z "${QKB_CLAIMS_DIR:-}" ]; then
        completed=" "
        for status_file in "$QKB_SWEEP_DIR"*/shard_*/run_*/run_status.json; do
            if grep -q '"status": "COMPLETED"' "$status_file"; then
                shard_name="$(basename "$(dirname "$(dirname "$status_file")")")"
                completed+="$((10#${shard_name#shard_})) "
            fi
        done
        candidates="${shards:-$(seq -s ' ' 0 $((QKB_SHARD_COUNT - 1)))}"
        shards=""
        for index in $candidates; do
            case "$completed" in
                *" $index "*) ;;
                *) shards+="$index " ;;
            esac
        done
        if [ -z "$shards" ]; then
            echo "All shards are already completed; nothing to run."
            exit 0
        fi
    fi
fi

devices="${QKB_DEVICES:-cpu}"
case "$devices" in
    *cuda*)
        # Stop before claiming any study if the GPU disagrees with the CPU.
        "$PYTHON" utils/check_device_equivalence.py \
            --device "${devices%% *}" \
            --report "outdir/device_checks/device_check_${SLURM_JOB_ID}_restart${restart_count}.json"
        ;;
esac

if [ -n "${QKB_CLAIMS_DIR:-}" ]; then
    # Free the studies of jobs that ended (cancelled, failed, requeued) before
    # finishing them; claims of jobs that still run or wait are kept. An empty
    # or failed job listing would free the studies of live jobs, so stop then.
    live_jobs="$(squeue -h -u "$(id -un)" -o %i)"
    case " $(echo $live_jobs) " in
        *" $SLURM_JOB_ID "*) ;;
        *)
            echo "squeue does not list this job ($SLURM_JOB_ID); not releasing claims." >&2
            exit 1
            ;;
    esac
    # shellcheck disable=SC2086
    "$PYTHON" utils/release_claims.py --claims-dir "$QKB_CLAIMS_DIR" \
        --live-jobs $live_jobs \
        --job-id "$SLURM_JOB_ID" --restart "$restart_count"
fi

optional_arguments=()
if [ -n "${QKB_N_TRIALS:-}" ]; then
    optional_arguments+=(--n-trials "$QKB_N_TRIALS")
fi
if [ -n "${QKB_CLAIMS_DIR:-}" ]; then
    optional_arguments+=(--claims-dir "$QKB_CLAIMS_DIR")
else
    optional_arguments+=(--shard-count "$QKB_SHARD_COUNT")
    if [ -n "$shards" ]; then
        # shellcheck disable=SC2206
        optional_arguments+=(--shards $shards)
    fi
fi
if [ -n "${QKB_STUDY_ORDER:-}" ]; then
    optional_arguments+=(--study-order "$QKB_STUDY_ORDER")
fi
if [ -n "${QKB_MIN_FEATURES:-}" ]; then
    optional_arguments+=(--min-features "$QKB_MIN_FEATURES")
fi
if [ -n "${QKB_MAX_FEATURES:-}" ]; then
    optional_arguments+=(--max-features "$QKB_MAX_FEATURES")
fi
if [ -n "${skip_dirs// /}" ]; then
    # shellcheck disable=SC2206
    optional_arguments+=(--skip-studies-in $skip_dirs)
fi

# shellcheck disable=SC2206
device_arguments=($devices)
"$PYTHON" utils/run_shards.py \
    --config "$QKB_CONFIG" \
    --sweep-dir "$sweep_dir" \
    --workers "${QKB_WORKERS:-$SLURM_CPUS_PER_TASK}" \
    --threads-per-worker 1 \
    --devices "${device_arguments[@]}" \
    --seed-offset "$QKB_SEED_OFFSET" \
    "${optional_arguments[@]}"
