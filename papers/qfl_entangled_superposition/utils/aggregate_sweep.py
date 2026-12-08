"""Aggregate the structured metrics of a finished sweep.

Reads ``sweep_status.json`` and every completed run's ``metrics.json`` (never
log text), then writes ``summary.json``, ``summary.csv`` and ``summary.md`` next
to the sweep status. Applies the selection rule and paired comparisons that the
sweep plan declared before launch.

Usage (from the paper directory)::

    python utils/aggregate_sweep.py outdir/sweep_<id>_<stamp>
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DEPTH_METRICS = (
    ("final_test", "accuracy"),
    ("final_validation", "accuracy"),
    ("final_test", "fidelity_to_full"),
    ("final_test", "entanglement_entropy"),
    ("final_test", "kl_to_full"),
)
_INDEX = re.compile(r"^(?P<key>[^\[]+)(?:\[(?P<index>-?\d+)\])?$")


def get_metric(metrics: dict, path: str) -> float:
    """Resolve a dotted path such as ``final_test.accuracy[-1]`` in a metrics dict.

    Parameters
    ----------
    metrics : dict
        Parsed ``metrics.json``.
    path : str
        Dotted keys; a trailing ``[i]`` indexes a list.

    Returns
    -------
    float
        The addressed value.

    Raises
    ------
    KeyError
        If a key is missing.
    ValueError
        If a token is malformed or the value is not finite.
    """
    node = metrics
    for token in path.split("."):
        match = _INDEX.match(token)
        if match is None:
            raise ValueError(f"Bad metric path token '{token}' in '{path}'")
        node = node[match["key"]]
        if match["index"] is not None:
            node = node[int(match["index"])]
    value = float(node)
    if not math.isfinite(value):
        raise ValueError(f"Metric {path} is not finite")
    return value


def load_completed_runs(sweep_dir: Path) -> tuple[dict, dict[tuple[str, int], dict]]:
    """Return the sweep status and ``{(candidate, seed): metrics}`` for completed runs."""
    status = json.loads((sweep_dir / "sweep_status.json").read_text(encoding="utf-8"))
    runs = {}
    for run in status["runs"]:
        if run["status"] != "COMPLETED":
            continue
        metrics = json.loads(
            (sweep_dir / run["metrics_path"]).read_text(encoding="utf-8")
        )
        runs[(run["candidate"]["name"], run["seed"])] = metrics
    return status, runs


def _mean_std(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    return float(array.mean()), float(array.std(ddof=1)) if len(array) > 1 else 0.0


def summarize(sweep_dir: Path, plan: dict) -> dict:
    """Build the candidate table, selection result and paired comparisons.

    Parameters
    ----------
    sweep_dir : pathlib.Path
        Sweep directory containing ``sweep_status.json``.
    plan : dict
        The sweep plan (``seeds``, ``candidates``, optional ``selection`` and
        ``comparisons``).

    Returns
    -------
    dict
        Summary with ``coverage``, ``candidates``, ``selection`` and
        ``comparisons`` entries; status ``COMPLETE SWEEP`` only if every planned
        candidate-by-seed run is present and finite.
    """
    _, runs = load_completed_runs(sweep_dir)
    seeds = plan["seeds"]
    expected = {(c["name"], s) for c in plan["candidates"] for s in seeds}
    observed = set(runs)
    summary: dict = {
        "sweep_id": plan["sweep_id"],
        "coverage": {
            "expected_runs": len(expected),
            "observed_runs": len(observed & expected),
            "missing": sorted(
                f"{name}/seed{seed}" for name, seed in expected - observed
            ),
            "unexpected": sorted(
                f"{name}/seed{seed}" for name, seed in observed - expected
            ),
        },
    }
    summary["status"] = (
        "COMPLETE SWEEP"
        if not summary["coverage"]["missing"] and not summary["coverage"]["unexpected"]
        else "PARTIAL SWEEP"
    )

    rows = []
    for candidate in plan["candidates"]:
        name = candidate["name"]
        mine = [runs[(name, s)] for s in seeds if (name, s) in runs]
        row = {
            "candidate": name,
            "successful_runs": len(mine),
            "expected_runs": len(seeds),
            "overrides": candidate["overrides"],
        }
        if mine:
            depth_count = len(mine[0]["final_test"]["accuracy"])
            for split, metric in DEPTH_METRICS:
                # Fidelity and entropy are null for the classical baseline.
                if mine[0][split][metric] is None:
                    continue
                for depth in range(depth_count):
                    mean, std = _mean_std([m[split][metric][depth] for m in mine])
                    row[f"{split}.{metric}.L{depth + 1}"] = {"mean": mean, "std": std}
            mean, std = _mean_std([float(m["rounds_with_update"]) for m in mine])
            row["rounds_with_update"] = {"mean": mean, "std": std}
        rows.append(row)
    summary["candidates"] = rows

    selection = plan.get("selection")
    summary["selection"] = None
    if selection:
        summary["selection"] = {"rule": selection, "groups": {}}
        for group, names in selection["groups"].items():
            scored = []
            for name in names:
                values = [
                    get_metric(runs[(name, s)], selection["metric"])
                    for s in seeds
                    if (name, s) in runs
                ]
                if len(values) == len(seeds):
                    scored.append((name, *_mean_std(values)))
            if not scored:
                summary["selection"]["groups"][group] = {
                    "status": "no complete candidate"
                }
                continue
            sign = 1.0 if selection["direction"] == "maximize" else -1.0
            scored.sort(key=lambda item: -sign * item[1])
            best_name, best_mean, best_std = scored[0]
            tied = [
                n
                for n, mean, _ in scored
                if abs(mean - best_mean) <= selection["tie_tolerance"]
            ]
            exceeds = len(scored) < 2 or abs(best_mean - scored[1][1]) > max(
                best_std, scored[1][2]
            )
            summary["selection"]["groups"][group] = {
                "ranking": [
                    {"candidate": n, "mean": m, "std": s} for n, m, s in scored
                ],
                "selected": best_name if len(tied) == 1 else None,
                "tied": tied if len(tied) > 1 else [],
                "leading_exceeds_observed_variability": bool(exceeds),
                "complete_candidates": len(scored),
                "planned_candidates": len(names),
            }

    summary["comparisons"] = []
    for spec in plan.get("comparisons", []):
        paired = [
            (
                get_metric(runs[(spec["a"], s)], spec["metric"]),
                get_metric(runs[(spec["b"], s)], spec["metric"]),
            )
            for s in seeds
            if (spec["a"], s) in runs and (spec["b"], s) in runs
        ]
        entry = {**spec, "n_pairs": len(paired)}
        if len(paired) >= 2:
            differences = np.array([a - b for a, b in paired])
            entry.update(
                mean_a=float(np.mean([a for a, _ in paired])),
                mean_b=float(np.mean([b for _, b in paired])),
                mean_difference=float(differences.mean()),
                std_difference=float(differences.std(ddof=1)),
                paired_t_pvalue=float(
                    stats.ttest_rel(
                        [a for a, _ in paired], [b for _, b in paired]
                    ).pvalue
                ),
                wins_for_a=int((differences > 0).sum()),
            )
        summary["comparisons"].append(entry)
    return summary


def write_summary(sweep_dir: Path, summary: dict) -> None:
    """Write ``summary.json``, ``summary.csv`` and ``summary.md``."""
    (sweep_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    columns = sorted({k for row in summary["candidates"] for k in row if "." in k})
    with (sweep_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["candidate", "successful_runs", "expected_runs"]
            + [f"{c}_mean" for c in columns]
            + [f"{c}_std" for c in columns]
        )
        for row in summary["candidates"]:
            writer.writerow(
                [row["candidate"], row["successful_runs"], row["expected_runs"]]
                + [row.get(c, {}).get("mean", "") for c in columns]
                + [row.get(c, {}).get("std", "") for c in columns]
            )
    lines = [f"# Sweep {summary['sweep_id']} - {summary['status']}", ""]
    lines += [
        "| Candidate | Runs | Test acc L1 | Test acc L2 | Test acc L3 |",
        "|---|---|---|---|---|",
    ]
    for row in summary["candidates"]:
        cells = []
        for depth in (1, 2, 3):
            cell = row.get(f"final_test.accuracy.L{depth}")
            cells.append(f"{cell['mean']:.4f} +- {cell['std']:.4f}" if cell else "-")
        lines.append(
            f"| {row['candidate']} | {row['successful_runs']}/{row['expected_runs']} | "
            + " | ".join(cells)
            + " |"
        )
    (sweep_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sweep_dir", type=Path)
    args = parser.parse_args()
    sweep_dir = args.sweep_dir.resolve()
    plan = json.loads((sweep_dir / "plan.json").read_text(encoding="utf-8"))
    summary = summarize(sweep_dir, plan)
    write_summary(sweep_dir, summary)
    print(
        f"{summary['status']}: {summary['coverage']['observed_runs']}/{summary['coverage']['expected_runs']} runs -> {sweep_dir / 'summary.json'}"
    )


if __name__ == "__main__":
    main()
