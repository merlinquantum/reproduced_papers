"""Check which studies of a configuration are finished across sweep directories.

Work on one configuration can be spread over several sweep directories: an
interrupted sweep whose finished studies were reused, a restarted job, and a
CPU and a GPU job that shared a claims directory. This script reads every
``results.jsonl`` of the given directories and reports, for one seed offset,
how many studies are finished, which are missing or duplicated, how the
finished ones split by device, and (with ``--claims-dir``) which missing
studies are still claimed.

Example::

    python papers/quantum_kernel_benchmark/utils/sweep_coverage.py \\
        --config configs/performance_grid_original.json \\
        --sweep-dir outdir/sweep_a outdir/sweep_b --claims-dir outdir/claims_x
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parents[1]
for path in (REPO_ROOT, PROJECT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from lib.data import expand_dataset_configs  # noqa: E402
from lib.runner import (  # noqa: E402
    enumerate_studies,
    placeholder_dataset,
)
from lib.work_sharing import (  # noqa: E402
    claim_path,
    collect_finished_rows,
    done_path,
    read_claim,
)

from runtime_lib.config import deep_update, load_config  # noqa: E402


def coverage(
    cfg: dict, sweep_dirs: list[Path], seed_offset: int, claims_dir: Path | None
) -> dict:
    """Return the coverage report of one configuration and seed offset.

    Parameters
    ----------
    cfg : dict
        Resolved configuration (defaults plus the sweep config).
    sweep_dirs : list of pathlib.Path
        Sweep directories to read.
    seed_offset : int
        Only rows with this ``seed_offset`` count.
    claims_dir : pathlib.Path or None
        Shared claims directory, to classify missing studies.

    Returns
    -------
    dict
        Counts, missing and duplicated study indices, and missing studies by
        dataset width.
    """
    placeholders = [
        placeholder_dataset(entry) for entry in expand_dataset_configs(cfg["datasets"])
    ]
    studies = enumerate_studies(cfg, placeholders)
    rows = [
        row
        for row in collect_finished_rows(sweep_dirs)
        if int(row["seed_offset"]) == seed_offset
    ]
    counts = Counter(int(row["study_index"]) for row in rows)
    missing = sorted(set(range(len(studies))) - set(counts))
    held, unclaimed = [], []
    for index in missing:
        if claims_dir is not None and claim_path(claims_dir, index).exists():
            if not done_path(claims_dir, index).exists():
                held.append(
                    {
                        "study_index": index,
                        "job_id": read_claim(claim_path(claims_dir, index)).get(
                            "job_id"
                        ),
                    }
                )
                continue
        unclaimed.append(index)
    missing_by_width = Counter(studies[i].dataset.num_features for i in missing)
    return {
        "planned_studies": len(studies),
        "finished_studies": len(counts),
        "finished_by_device": dict(
            Counter(str(row.get("device", "cpu")) for row in rows)
        ),
        "duplicated_study_indices": sorted(i for i, c in counts.items() if c > 1),
        "missing_studies": len(missing),
        "missing_held_by_a_claim": held,
        "missing_unclaimed": unclaimed,
        "missing_by_num_features": dict(sorted(missing_by_width.items())),
        "complete": not missing and not any(c > 1 for c in counts.values()),
    }


def main(argv: list[str] | None = None) -> int:
    """Print the coverage report; exit 1 with --require-complete if incomplete."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--config", required=True, help="Config relative to the paper folder"
    )
    parser.add_argument("--sweep-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--claims-dir", type=Path, default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args(argv)
    cfg = deep_update(
        load_config(PROJECT_DIR / "configs" / "defaults.json"),
        load_config(PROJECT_DIR / args.config),
    )
    report = coverage(cfg, args.sweep_dir, args.seed_offset, args.claims_dir)
    text = json.dumps(report, indent=2)
    if args.json_out is not None:
        args.json_out.write_text(text + "\n", encoding="utf-8")
    shown = dict(report)
    for key in ("missing_unclaimed", "missing_held_by_a_claim"):
        if len(shown[key]) > 20:
            shown[key] = f"{len(shown[key])} studies (see --json-out)"
    print(json.dumps(shown, indent=2))
    return 1 if args.require_complete and not report["complete"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
