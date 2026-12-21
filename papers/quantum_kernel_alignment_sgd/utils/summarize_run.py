#!/usr/bin/env python3
"""Tabulate one run's ``metrics.json``: one row per variant, mean and spread over seeds.

Usage, from the paper folder::

    python utils/summarize_run.py outdir/run_YYYYMMDD-HHMMSS results/<name>.md \
        --metrics final_test_accuracy final_theta_error_mod_pi

The table is computed from the per-seed values stored in ``metrics.json``, never
from the log. It is written to the run directory and to the given path.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path


def summarize_variant(per_seed: list[dict], metric: str) -> dict:
    """Aggregate one metric of one variant over its seeds.

    Parameters
    ----------
    per_seed : list[dict]
        Per-seed summaries of the variant, as stored in ``metrics.json``.
    metric : str
        Metric name. A seed whose value is null (for example a target accuracy
        that was never reached) is counted as missing, not as zero.

    Returns
    -------
    dict
        ``mean``, ``std`` (sample standard deviation, ``nan`` for one value),
        ``minimum``, ``maximum``, ``observed`` (seeds with a finite value) and
        ``expected`` (all seeds).

    Raises
    ------
    KeyError
        If a seed does not report the metric at all.
    """
    values = [seed_summary[metric] for seed_summary in per_seed]
    finite = [
        float(value)
        for value in values
        if value is not None and math.isfinite(float(value))
    ]
    if not finite:
        return {
            "mean": math.nan,
            "std": math.nan,
            "minimum": math.nan,
            "maximum": math.nan,
            "observed": 0,
            "expected": len(values),
        }
    return {
        "mean": statistics.fmean(finite),
        "std": statistics.stdev(finite) if len(finite) > 1 else math.nan,
        "minimum": min(finite),
        "maximum": max(finite),
        "observed": len(finite),
        "expected": len(values),
    }


def build_table(metrics: dict, metric_names: list[str]) -> str:
    """Render the variant-by-metric table as Markdown.

    Parameters
    ----------
    metrics : dict
        Parsed ``metrics.json`` of one run.
    metric_names : list[str]
        Metrics to tabulate, in column order.

    Returns
    -------
    str
        Markdown table. Each cell reads ``mean ± std [min, max] (observed/expected)``.
    """
    header = ["Variant", *metric_names]
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
    ]
    for variant_name, variant in metrics["variants"].items():
        cells = [variant_name]
        for metric in metric_names:
            summary = summarize_variant(variant["per_seed"], metric)
            cells.append(
                f"{summary['mean']:.4f} ± {summary['std']:.4f} "
                f"[{summary['minimum']:.4f}, {summary['maximum']:.4f}] "
                f"({summary['observed']}/{summary['expected']})"
            )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def verify_selection(
    metrics: dict, candidate_order: list[str], metric: str, direction: str
) -> str:
    """Check sweep coverage and recompute the selection from per-seed values.

    Parameters
    ----------
    metrics : dict
        Parsed ``metrics.json`` of a run whose variants are sweep candidates.
    candidate_order : list[str]
        Candidate names in config order, which breaks exact ties.
        ``metrics.json`` stores its keys sorted, so the order is read from
        ``config_snapshot.json``.
    metric : str
        Selection metric.
    direction : str
        ``"maximize"`` or ``"minimize"``.

    Returns
    -------
    str
        Report: observed and expected candidate-by-seed cells, the leader under
        the rule "best full-precision mean, first listed on exact ties", the
        candidates exactly tied with it, those within one standard error of it,
        and whether the runner recorded the same selection.

    Raises
    ------
    ValueError
        If a cell is missing, duplicated or non-finite.
    """
    sign = {"maximize": 1.0, "minimize": -1.0}[direction]
    expected_seeds = list(metrics["seeds"])
    means = {}
    standard_errors = {}
    if sorted(candidate_order) != sorted(metrics["variants"]):
        raise ValueError("Candidates in the config and in the metrics differ")
    for name in candidate_order:
        variant = metrics["variants"][name]
        observed_seeds = [seed_summary["seed"] for seed_summary in variant["per_seed"]]
        if observed_seeds != expected_seeds:
            raise ValueError(f"{name}: seeds {observed_seeds} != {expected_seeds}")
        summary = summarize_variant(variant["per_seed"], metric)
        if summary["observed"] != summary["expected"]:
            raise ValueError(f"{name}: non-finite or missing {metric}")
        means[name] = summary["mean"]
        spread = 0.0 if math.isnan(summary["std"]) else summary["std"]
        standard_errors[name] = spread / math.sqrt(summary["observed"])
    leader = max(means, key=lambda name: sign * means[name])
    exact_ties = [name for name in means if means[name] == means[leader]]
    within_one_standard_error = [
        name
        for name in means
        if abs(means[name] - means[leader]) <= standard_errors[leader]
    ]
    cells = len(means) * len(expected_seeds)
    return (
        f"Selection check on {metric} ({direction}): "
        f"{cells}/{cells} candidate-by-seed cells observed, all finite.\n"
        f"Leader (first listed on exact ties): {leader}, mean {means[leader]!r}.\n"
        f"Exactly tied with the leader ({len(exact_ties)}): {exact_ties}\n"
        f"Within one standard error of the leader "
        f"({len(within_one_standard_error)}): {within_one_standard_error}\n"
        f"Runner's recorded selection: {metrics['selected_variant']} "
        f"({'matches' if metrics['selected_variant'] == leader else 'DIFFERS'}).\n"
    )


def main() -> None:
    """Parse the command line and write the table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output_path", type=Path)
    parser.add_argument("--metrics", nargs="+", required=True)
    parser.add_argument(
        "--label",
        required=True,
        help="Result-scope label, for example 'paper-accurate' or 'partial'.",
    )
    parser.add_argument(
        "--select-metric",
        default=None,
        help="Recompute the sweep selection on this metric. Default value is None.",
    )
    parser.add_argument(
        "--select-direction", choices=("maximize", "minimize"), default="maximize"
    )
    arguments = parser.parse_args()

    metrics = json.loads(
        (arguments.run_dir / "metrics.json").read_text(encoding="utf-8")
    )
    table = build_table(metrics, arguments.metrics)
    text = (
        f"Experiment: {metrics['experiment']} ({arguments.label})\n\n"
        f"Run: {arguments.run_dir.name}; method: {metrics['method']}; "
        f"seeds: {metrics['seeds']}; selected variant: {metrics['selected_variant']}\n\n"
        "Cells: mean ± sample standard deviation [minimum, maximum] "
        "(seeds with a value / seeds run).\n\n" + table
    )
    if arguments.select_metric is not None:
        config_snapshot = json.loads(
            (arguments.run_dir / "config_snapshot.json").read_text(encoding="utf-8")
        )
        text += "\n" + verify_selection(
            metrics,
            [variant["name"] for variant in config_snapshot["variants"]],
            arguments.select_metric,
            arguments.select_direction,
        )
    arguments.output_path.parent.mkdir(parents=True, exist_ok=True)
    arguments.output_path.write_text(text, encoding="utf-8")
    (arguments.run_dir / arguments.output_path.name).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
