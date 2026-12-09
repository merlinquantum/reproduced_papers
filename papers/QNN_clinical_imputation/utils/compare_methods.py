"""Build the method comparison table from sweep summaries.

Reads ``sweep_summary.json`` of one or more sweeps (same seeds), merges their
methods and writes a JSON table and a Markdown table: per method the mean,
sample standard deviation and median over seeds of the downstream AUC and of
the target-feature RMSE, and the paired per-seed AUC difference against a
reference method.

Comparison rule, fixed before the sweeps: two methods are "not
separated" when the absolute mean paired difference is below twice the
standard error of the paired differences.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path


def merge_summaries(summary_paths: list[Path]) -> tuple[list[int], dict[str, dict]]:
    """Merge the methods of several sweep summaries.

    Parameters
    ----------
    summary_paths : list[pathlib.Path]
        ``sweep_summary.json`` files written by ``utils/run_seeds.py``.

    Returns
    -------
    tuple[list[int], dict[str, dict]]
        The common seed list and, per method, its ``auc`` and ``target_rmse``
        statistics. A method present in several sweeps (the shared base
        imputer) must have identical per-seed AUC values in all of them.

    Raises
    ------
    ValueError
        If the sweeps do not share the same seeds, or a shared method
        differs between sweeps.
    """
    seeds: list[int] | None = None
    methods: dict[str, dict] = {}
    for path in summary_paths:
        summary = json.loads(Path(path).read_text(encoding="utf-8"))
        if "planned_seeds" in summary:
            # File written by utils/merge_sweep_attempts.py: only a sweep with
            # full coverage may enter a comparison table.
            if summary["status"] != "COMPLETE":
                raise ValueError(f"{path} is a {summary['status']} sweep")
            summary = summary["summary"]
        if seeds is None:
            seeds = summary["seeds"]
        elif summary["seeds"] != seeds:
            raise ValueError(f"{path} has seeds {summary['seeds']}, expected {seeds}")
        for name, entry in summary["methods"].items():
            if name in methods:
                if methods[name]["auc"]["per_seed"] != entry["auc"]["per_seed"]:
                    raise ValueError(f"method {name!r} differs between sweeps ({path})")
                continue
            methods[name] = entry
    if seeds is None:
        raise ValueError("no summary given")
    return seeds, methods


def comparison_table(methods: dict[str, dict], reference: str) -> list[dict]:
    """Compute the table rows, sorted by decreasing mean AUC.

    Parameters
    ----------
    methods : dict[str, dict]
        Output of :func:`merge_summaries`.
    reference : str
        Method against which paired differences are taken.

    Returns
    -------
    list[dict]
        One row per method.
    """
    reference_aucs = methods[reference]["auc"]["per_seed"]
    rows = []
    for name, entry in methods.items():
        aucs = entry["auc"]["per_seed"]
        differences = [value - base for value, base in zip(aucs, reference_aucs)]
        mean_difference = statistics.fmean(differences)
        standard_error = (
            statistics.stdev(differences) / math.sqrt(len(differences))
            if len(differences) > 1
            else float("nan")
        )
        rmse = entry["target_rmse"]
        rows.append(
            {
                "method": name,
                "n_seeds": len(aucs),
                "auc_mean": entry["auc"]["mean"],
                "auc_std": entry["auc"]["std"],
                "auc_median": entry["auc"]["median"],
                "target_rmse_mean": None if rmse is None else rmse["mean"],
                "target_rmse_std": None if rmse is None else rmse["std"],
                "paired_auc_difference_mean": mean_difference,
                "paired_auc_difference_standard_error": standard_error,
                "separated_from_reference": (
                    None
                    if name == reference
                    else abs(mean_difference) >= 2.0 * standard_error
                ),
            }
        )
    return sorted(rows, key=lambda row: row["auc_mean"], reverse=True)


def to_markdown(rows: list[dict], reference: str) -> str:
    """Render the rows as a Markdown table."""

    def number(value, digits=4):
        return "n/a" if value is None else f"{value:.{digits}f}"

    lines = [
        f"| Method | Seeds | AUC mean | AUC std | AUC median | Target RMSE mean | Target RMSE std | Paired AUC diff vs `{reference}` (mean +/- SE) | Separated |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        separated = {None: "reference", True: "yes", False: "no"}[
            row["separated_from_reference"]
        ]
        lines.append(
            f"| `{row['method']}` | {row['n_seeds']} | {number(row['auc_mean'])} | "
            f"{number(row['auc_std'])} | {number(row['auc_median'])} | "
            f"{number(row['target_rmse_mean'])} | {number(row['target_rmse_std'])} | "
            f"{row['paired_auc_difference_mean']:+.4f} +/- "
            f"{row['paired_auc_difference_standard_error']:.4f} | {separated} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "summaries", nargs="+", type=Path, help="sweep_summary.json files"
    )
    parser.add_argument("--reference", required=True, help="reference method name")
    parser.add_argument(
        "--output-prefix",
        required=True,
        type=Path,
        help="writes <prefix>.json and <prefix>.md",
    )
    args = parser.parse_args()
    seeds, methods = merge_summaries(args.summaries)
    rows = comparison_table(methods, args.reference)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seeds": seeds,
        "reference": args.reference,
        "sources": [path.as_posix() for path in args.summaries],
        "rows": rows,
        "per_seed_auc": {
            name: entry["auc"]["per_seed"] for name, entry in methods.items()
        },
    }
    args.output_prefix.with_suffix(".json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    args.output_prefix.with_suffix(".md").write_text(
        to_markdown(rows, args.reference), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
