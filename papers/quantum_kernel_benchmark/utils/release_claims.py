"""Release study claims whose owner job ended before the study finished.

A cancelled, failed or requeued job leaves ``<index>.claim`` files without a
``<index>.done`` marker. Deleting them lets the next worker that reaches those
studies run them. ``utils/slurm_run_shards.sbatch`` calls this at every job
start, with the ids of the jobs that are still queued or running.

Example (inside a Slurm job)::

    python utils/release_claims.py --claims-dir outdir/claims_x \\
        --live-jobs $(squeue -h -u "$USER" -o %i) \\
        --job-id "$SLURM_JOB_ID" --restart "${SLURM_RESTART_COUNT:-0}"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parents[1]
# lib/__init__.py imports the repository's shared runtime_lib.
for path in (REPO_ROOT, PROJECT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from lib.work_sharing import release_orphan_claims  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Release orphaned claims and print what was released."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--claims-dir", type=Path, required=True)
    parser.add_argument(
        "--live-jobs",
        nargs="*",
        default=[],
        help="Ids of jobs that still run or wait; their claims are kept",
    )
    parser.add_argument("--job-id", default=None, help="Id of the calling job")
    parser.add_argument(
        "--restart",
        type=int,
        default=0,
        help="Restart count of the calling job; its earlier incarnations' claims "
        "are released. Default value is 0.",
    )
    args = parser.parse_args(argv)
    if not args.claims_dir.is_dir():
        print(
            f"CLAIMS_RELEASED | count=0 | claims_dir={args.claims_dir} does not exist yet"
        )
        return 0
    released = release_orphan_claims(
        args.claims_dir, args.live_jobs, args.job_id, args.restart
    )
    print(f"CLAIMS_RELEASED | count={len(released)} | study_indices={released}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
