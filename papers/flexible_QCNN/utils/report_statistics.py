"""Claim-level statistics for Table III and Fig. 6 from the sweep artifacts.

Usage (from the paper folder)::

    python utils/report_statistics.py --original outdir/<S1> \
        --classical outdir/<S2b> --fig6 outdir/<S3b>

Reads only structured artifacts (``summary.json``, ``losses.csv``) and writes
``results/statistics.json`` and ``results/statistics.md``:

* C2, Table III: per (pair, stride), the exact QCNNFS (= linear CPNN)
  mean on the 128-image subsets with a 95 % t-interval over seeds, and the
  paper's value with its 95 % Wilson interval on 128 images.
* C3, stride effect: paired differences between stride settings over seeds
  (same seed = same test subset and initialisation), on the subsets and on
  the full test pair, with 95 % t-intervals.
* C6, Fig. 6: final train-validation gap and the roughness of the
  validation-loss curve (std of epoch-to-epoch log-loss changes over epochs
  51-150) per (pair, model, activation), mean +- std over seeds.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from scipy import stats

PAPER_DIR = Path(__file__).resolve().parents[1]
STRIDES = ["1-1", "1-2", "2-1"]
SUBSET_SIZE = 128


def t_interval(values: list[float]) -> tuple[float, float, float]:
    """Mean and 95 % Student-t interval over seeds."""
    mean = statistics.fmean(values)
    half = float(
        stats.t.ppf(0.975, len(values) - 1)
        * statistics.stdev(values)
        / math.sqrt(len(values))
    )
    return mean, mean - half, mean + half


def wilson(proportion: float, n: int) -> tuple[float, float]:
    """95 % Wilson score interval for a proportion measured on n items."""
    z = 1.959963984540054
    centre = (proportion + z**2 / (2 * n)) / (1 + z**2 / n)
    half = (
        z
        * math.sqrt(proportion * (1 - proportion) / n + z**2 / (4 * n**2))
        / (1 + z**2 / n)
    )
    return centre - half, centre + half


def exact_by_seed(summary: dict, split: str) -> dict:
    """``{(pair, stride): {seed: accuracy}}`` for exact QCNNFS."""
    table: dict = defaultdict(dict)
    for r in summary["records"]:
        if (
            r["model"] == "qcnnfs"
            and r["qae_bits"] == "exact"
            and r["shots"] == "exact"
            and r["split"] == split
        ):
            table[(r["pair"], r["stride"])][r["seed"]] = r["accuracy"]
    return table


def table3_statistics(original: dict) -> list[dict]:
    rows = []
    subset = exact_by_seed(original, "test_subset")
    full = exact_by_seed(original, "test")
    for (pair, stride), by_seed in sorted(subset.items()):
        paper = original["paper_table3_percent"][pair][stride] / 100
        mean, low, high = t_interval(list(by_seed.values()))
        paper_low, paper_high = wilson(paper, SUBSET_SIZE)
        rows.append(
            {
                "pair": pair,
                "stride": stride,
                "n_seeds": len(by_seed),
                "exact_subset_mean": mean,
                "exact_subset_ci95": [low, high],
                "exact_subset_std": statistics.stdev(by_seed.values()),
                "exact_full_test_mean": statistics.fmean(full[(pair, stride)].values()),
                "paper": paper,
                "paper_wilson_ci95": [paper_low, paper_high],
                "difference_pp": 100 * (mean - paper),
                "intervals_overlap": low <= paper_high and paper_low <= high,
            }
        )
    return rows


def stride_statistics(original: dict) -> list[dict]:
    rows = []
    for split in ("test_subset", "test"):
        table = exact_by_seed(original, split)
        for pair in sorted({p for p, _ in table}, reverse=True):
            for a, b in combinations(STRIDES, 2):
                seeds = sorted(table[(pair, a)])
                diffs = [table[(pair, a)][s] - table[(pair, b)][s] for s in seeds]
                mean, low, high = t_interval(diffs)
                rows.append(
                    {
                        "split": split,
                        "pair": pair,
                        "comparison": f"{a} minus {b}",
                        "mean_pp": 100 * mean,
                        "ci95_pp": [100 * low, 100 * high],
                        "excludes_zero": low > 0 or high < 0,
                        "n_seeds": len(diffs),
                    }
                )
    return rows


def fig6_statistics(fig6_dir: Path) -> list[dict]:
    curves: dict = defaultdict(lambda: defaultdict(dict))
    with (fig6_dir / "losses.csv").open() as handle:
        for row in csv.DictReader(handle):
            key = (row["pair"], row["model"], row["activation"])
            curves[key][int(row["seed"])][int(row["epoch"])] = (
                float(row["train_loss"]),
                float(row["val_loss"]),
            )
    rows = []
    for (pair, model, activation), by_seed in sorted(curves.items()):
        roughness, gaps = [], []
        for epochs in by_seed.values():
            last = max(epochs)
            val = [math.log(epochs[e][1]) for e in range(51, last + 1)]
            roughness.append(statistics.stdev(b - a for a, b in zip(val, val[1:])))
            gaps.append(epochs[last][1] - epochs[last][0])
        rows.append(
            {
                "pair": pair,
                "model": model,
                "activation": activation,
                "n_seeds": len(by_seed),
                "val_log_loss_roughness_mean": statistics.fmean(roughness),
                "val_log_loss_roughness_std": statistics.stdev(roughness),
                "final_gap_mean": statistics.fmean(gaps),
                "final_gap_std": statistics.stdev(gaps),
            }
        )
    return rows


def baseline_rows(classical: dict) -> list[dict]:
    return [
        {k: r[k] for k in ("pair", "stride", "model", "split", "mean", "std", "n")}
        for r in classical["summary"]
    ]


def to_markdown(payload: dict) -> str:
    lines = [
        "## C2 - Table III, exact QCNNFS (= linear CPNN) vs paper",
        "",
        "| Pair | Stride | Ours, 128-image subsets (mean, 95 % CI, 5 seeds) | Ours, full test pair | Paper (95 % Wilson CI, n = 128) | Diff. (pp) | CIs overlap |",
        "|---|---|---|---|---|---:|---|",
    ]
    for r in payload["table3"]:
        lines.append(
            f"| {r['pair']} | ({r['stride'].replace('-', ', ')}) | {100 * r['exact_subset_mean']:.2f} "
            f"[{100 * r['exact_subset_ci95'][0]:.2f}, {100 * r['exact_subset_ci95'][1]:.2f}] | "
            f"{100 * r['exact_full_test_mean']:.2f} | {100 * r['paper']:.2f} "
            f"[{100 * r['paper_wilson_ci95'][0]:.2f}, {100 * r['paper_wilson_ci95'][1]:.2f}] | "
            f"{r['difference_pp']:+.2f} | {'yes' if r['intervals_overlap'] else 'no'} |"
        )
    lines += [
        "",
        "## C3 - stride effect, paired over seeds (exact model)",
        "",
        "| Split | Pair | Comparison | Mean diff. (pp) | 95 % CI (pp) | Excludes 0 |",
        "|---|---|---|---:|---|---|",
    ]
    for r in payload["strides"]:
        lines.append(
            f"| {r['split']} | {r['pair']} | {r['comparison']} | {r['mean_pp']:+.2f} | "
            f"[{r['ci95_pp'][0]:+.2f}, {r['ci95_pp'][1]:+.2f}] | {'yes' if r['excludes_zero'] else 'no'} |"
        )
    if payload.get("fig6"):
        lines += [
            "",
            "## C6 - Fig. 6 stability (mean +- std over seeds)",
            "",
            "| Pair | Model | Activation | Val log-loss roughness, epochs 51-150 | Final val - train loss |",
            "|---|---|---|---|---|",
        ]
        for r in payload["fig6"]:
            lines.append(
                f"| {r['pair']} | {r['model']} | {r['activation']} | "
                f"{r['val_log_loss_roughness_mean']:.4f} +- {r['val_log_loss_roughness_std']:.4f} | "
                f"{r['final_gap_mean']:+.4f} +- {r['final_gap_std']:.4f} |"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--classical", type=Path)
    parser.add_argument("--fig6", type=Path)
    args = parser.parse_args(argv)
    original = json.loads((args.original / "summary.json").read_text())
    payload = {
        "sources": {k: str(v) for k, v in vars(args).items() if v is not None},
        "table3": table3_statistics(original),
        "strides": stride_statistics(original),
    }
    if args.classical:
        payload["baselines"] = baseline_rows(
            json.loads((args.classical / "summary.json").read_text())
        )
    if args.fig6:
        payload["fig6"] = fig6_statistics(args.fig6)
    results = PAPER_DIR / "results"
    results.mkdir(exist_ok=True)
    (results / "statistics.json").write_text(json.dumps(payload, indent=2))
    markdown = to_markdown(payload)
    (results / "statistics.md").write_text(markdown)
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
