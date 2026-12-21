"""Phase 5 fair comparison on the Table III task (LOG.md, "Phase 5 Comparison Plan").

Reads the Phase 3 sweeps (exact and paper-precision QCNNFS with the linear
CPNN, and the classical baselines) and the merged Phase 4 photonic sweep.
Checks run coverage against the frozen plan and aggregates test accuracy over
seeds (mean and 95 % t-interval). It then applies the frozen pairwise rule:
paired by seed, a system wins only if the 95 % t-interval of the difference
excludes 0 and the mean difference is at least 1 pp; otherwise the pair is a
tie. Per-run wall-clock comes from each candidate's ``run_status.json``.

Writes ``comparison.json``, ``comparison.md`` and ``comparison.png`` to every
``--out`` directory.

Usage (from the repository root)::

    python papers/flexible_QCNN/utils/report_comparison.py \
        --qcnnfs <S1 sweep> --classical <S2b sweep> --photonic <merged photonic dir> \
        --out papers/flexible_QCNN/results
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats  # noqa: E402

PAPER_TABLE3 = {
    "6-9": {"1-1": 89.06, "1-2": 88.28, "2-1": 96.88},
    "3-6": {"1-1": 92.97, "1-2": 89.84, "2-1": 89.84},
}
SEEDS = (0, 1, 2, 3, 4)
PAIRS = ("6-9", "3-6")
SPLITS = ("test", "test_subset")
TIE_PP = 1.0
# Systems as (label, role, provenance, model, stride, record filter).
# Stride "n/a" marks stride-free models; photonic strides are [conv, pool].
SYSTEMS = [
    (
        "QCNNFS exact",
        "paper method, noise-free limit",
        "local Phase 3",
        "qcnnfs",
        None,
        {"qae_bits": "exact", "shots": "exact"},
    ),
    (
        "QCNNFS t=2 (paper precision)",
        "paper method, stated precision",
        "local Phase 3",
        "qcnnfs",
        None,
        {"qae_bits": "2", "shots": "exact"},
    ),
    (
        "Linear CPNN",
        "B1 (= exact QCNNFS decision)",
        "local Phase 3",
        "linear_cpnn",
        None,
        {},
    ),
    (
        "LeakyReLU CPNN",
        "B3 nonlinear, matched size",
        "local Phase 3",
        "leaky_relu_cpnn",
        None,
        {},
    ),
    (
        "Logistic regression",
        "B2 linear on 16 pixels",
        "local Phase 3",
        "logistic",
        "n/a",
        {},
    ),
    ("Majority class", "B4 floor", "local Phase 3", "majority", "n/a", {}),
    (
        "Photonic QCNN s=1, pool 2",
        "MerLin adaptation",
        "local Phase 4 (simulated)",
        "photonic_qcnn",
        "1-2",
        {},
    ),
    (
        "Photonic QCNN s=2, pool 2",
        "MerLin adaptation",
        "local Phase 4 (simulated)",
        "photonic_qcnn",
        "2-2",
        {},
    ),
]
CLASSICAL_STRIDES = ("1-1", "1-2", "2-1")
# Pairwise comparisons from the frozen plan: (A, B, stride of A, stride of B).
COMPARISONS = (
    [("QCNNFS exact", "LeakyReLU CPNN", s, s) for s in CLASSICAL_STRIDES]
    + [("QCNNFS exact", "Logistic regression", s, "n/a") for s in CLASSICAL_STRIDES]
    + [
        ("QCNNFS t=2 (paper precision)", "Majority class", s, "n/a")
        for s in CLASSICAL_STRIDES
    ]
    + [
        ("Photonic QCNN s=1, pool 2", "QCNNFS exact", "1-2", "1-2"),
        ("Photonic QCNN s=1, pool 2", "LeakyReLU CPNN", "1-2", "1-2"),
        ("Photonic QCNN s=1, pool 2", "Logistic regression", "1-2", "n/a"),
        ("Photonic QCNN s=2, pool 2", "Logistic regression", "2-2", "n/a"),
    ]
)


def _t_interval(values: list[float]) -> tuple[float, float]:
    mean = statistics.fmean(values)
    if len(values) < 2:
        return mean, float("nan")
    half = (
        stats.t.ppf(0.975, len(values) - 1)
        * statistics.stdev(values)
        / math.sqrt(len(values))
    )
    return mean, half


def _seconds(status: dict) -> float:
    parse = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00"))  # noqa: E731
    return (parse(status["completed_at"]) - parse(status["started_at"])).total_seconds()


def _candidate_timings(sweep_dir: Path) -> dict[tuple, list[float]]:
    """Wall-clock seconds per (model, pair, stride) from completed candidate runs."""
    timings = defaultdict(list)
    for status_path in sorted((sweep_dir / "candidates").glob("*/run_status.json")):
        status = json.loads(status_path.read_text())
        if status["status"] != "COMPLETED":
            raise ValueError(f"{status_path} is {status['status']}")
        candidate = status["candidate"]
        pair = "-".join(str(d) for d in candidate["pair"])
        stride = "-".join(str(s) for s in candidate.get("stride", [])) or "n/a"
        timings[(candidate["model"], pair, stride)].append(_seconds(status))
    return timings


def _load(args) -> tuple[list[dict], dict]:
    records, timings = [], defaultdict(list)
    for sweep_dir in (args.qcnnfs, args.classical):
        status = json.loads((sweep_dir / "sweep_status.json").read_text())
        if status["status"] != "COMPLETED":
            raise ValueError(f"{sweep_dir} sweep is {status['status']}")
        records += json.loads((sweep_dir / "summary.json").read_text())["records"]
        for key, values in _candidate_timings(sweep_dir).items():
            timings[key] += values
    merged = json.loads((args.photonic / "merged_summary.json").read_text())
    if merged["verdict"] != "COMPLETE SWEEP":
        raise ValueError(f"Photonic sweep is {merged['verdict']}")
    records += merged["records"]
    repo_root = Path(__file__).resolve().parents[3]
    for shard in merged["shards"]:
        for key, values in _candidate_timings(repo_root / shard["sweep_dir"]).items():
            timings[key] += values
    for record in records:
        for field in ("qae_bits", "shots"):
            if field in record:
                record[field] = str(record[field])
    return records, timings


def _values(records, model, pair, stride, split, filters) -> dict[int, float]:
    """``{seed: accuracy}`` for one system cell; rejects duplicates and non-finite values."""
    by_seed = {}
    for r in records:
        if (r["model"], r["pair"], r["stride"], r["split"]) != (
            model,
            pair,
            stride,
            split,
        ):
            continue
        if any(r.get(k) != v for k, v in filters.items()):
            continue
        if r["seed"] in by_seed:
            raise ValueError(
                f"Duplicate record {model} {pair} {stride} {split} seed {r['seed']}"
            )
        if not math.isfinite(r["accuracy"]):
            raise ValueError(
                f"Non-finite accuracy {model} {pair} {stride} seed {r['seed']}"
            )
        by_seed[r["seed"]] = 100 * r["accuracy"]
    return by_seed


def build(records: list[dict], timings: dict) -> dict:
    system_rows, cells = [], {}
    for label, role, provenance, model, stride_rule, filters in SYSTEMS:
        strides = CLASSICAL_STRIDES if stride_rule is None else (stride_rule,)
        for pair in PAIRS:
            for stride in strides:
                parameters = {
                    r["parameters"]
                    for r in records
                    if (r["model"], r["pair"], r["stride"]) == (model, pair, stride)
                }
                timing_model = "linear_cpnn" if model == "qcnnfs" else model
                seconds = timings.get((timing_model, pair, stride), [])
                for split in SPLITS:
                    by_seed = _values(records, model, pair, stride, split, filters)
                    cells[(label, pair, stride, split)] = by_seed
                    mean, half = (
                        _t_interval(list(by_seed.values()))
                        if by_seed
                        else (float("nan"),) * 2
                    )
                    system_rows.append(
                        {
                            "system": label,
                            "role": role,
                            "provenance": provenance,
                            "scope": "paper-accurate protocol, 5 seeds"
                            + (
                                "; simulated photonic adaptation"
                                if model == "photonic_qcnn"
                                else ""
                            ),
                            "pair": pair,
                            "stride": stride,
                            "split": split,
                            "successful_runs": len(by_seed),
                            "expected_runs": len(SEEDS),
                            "mean_pct": mean,
                            "ci95_half_pct": half,
                            "parameters": sorted(parameters),
                            "wall_clock_s_per_run": statistics.fmean(seconds)
                            if seconds
                            else None,
                            "status": "COMPLETE"
                            if sorted(by_seed) == list(SEEDS)
                            else "PARTIAL",
                        }
                    )
    paper_rows = [
        {
            "system": "QCNNFS (paper-reported)",
            "provenance": "paper Table III, single run, 128 images",
            "pair": pair,
            "stride": stride,
            "split": "test_subset",
            "value_pct": value,
        }
        for pair, by_stride in PAPER_TABLE3.items()
        for stride, value in by_stride.items()
    ]
    comparisons = []
    for a, b, stride_a, stride_b in COMPARISONS:
        for pair in PAIRS:
            for split in SPLITS:
                va, vb = (
                    cells[(a, pair, stride_a, split)],
                    cells[(b, pair, stride_b, split)],
                )
                if sorted(va) != list(SEEDS) or sorted(vb) != list(SEEDS):
                    raise ValueError(f"Incomplete seeds for {a} vs {b} {pair} {split}")
                diff = [va[s] - vb[s] for s in SEEDS]
                mean, half = _t_interval(diff)
                if mean - half > 0 and mean >= TIE_PP:
                    outcome = f"{a} better"
                elif mean + half < 0 and -mean >= TIE_PP:
                    outcome = f"{b} better"
                else:
                    outcome = "tie"
                comparisons.append(
                    {
                        "a": a,
                        "b": b,
                        "stride_a": stride_a,
                        "stride_b": stride_b,
                        "pair": pair,
                        "split": split,
                        "mean_diff_pp": mean,
                        "ci95_half_pp": half,
                        "seed_wins_a": sum(d > 0 for d in diff),
                        "outcome": outcome,
                    }
                )
    return {
        "tie_tolerance_pp": TIE_PP,
        "systems": system_rows,
        "paper_reported": paper_rows,
        "comparisons": comparisons,
    }


def _markdown(result: dict) -> str:
    lines = [
        "# Phase 5 comparison on the Table III task (full test pair unless noted)",
        "",
        "| System | Role | Provenance | Pair | Stride | Runs | Test acc. (%) | 128-subset acc. (%) | Params | Wall-clock / run (s) | Status |",
        "|---|---|---|---|---|---:|---:|---:|---|---:|---|",
    ]
    rows = {
        (r["system"], r["pair"], r["stride"], r["split"]): r for r in result["systems"]
    }
    for (system, pair, stride, split), r in rows.items():
        if split != "test":
            continue
        sub = rows[(system, pair, stride, "test_subset")]
        wall = (
            ""
            if r["wall_clock_s_per_run"] is None
            else f"{r['wall_clock_s_per_run']:.0f}"
        )
        lines.append(
            f"| {system} | {r['role']} | {r['provenance']} | {pair} | {stride} | "
            f"{r['successful_runs']}/{r['expected_runs']} | {r['mean_pct']:.2f} ± {r['ci95_half_pct']:.2f} | "
            f"{sub['mean_pct']:.2f} ± {sub['ci95_half_pct']:.2f} | {r['parameters']} | {wall} | {r['status']} |"
        )
    lines += [
        "",
        "Paper-reported (single run, 128 images): "
        + "; ".join(
            f"{p['pair']} {p['stride']}: {p['value_pct']:.2f}"
            for p in result["paper_reported"]
        ),
        "",
    ]
    lines += [
        f"Pairwise rule: paired by seed; a win needs the 95 % t-interval of the difference to exclude 0 "
        f"and |mean| ≥ {result['tie_tolerance_pp']:.0f} pp, else tie.",
        "",
        "| A | B | Pair | Stride A / B | Split | Mean diff A−B (pp) | Seeds A>B | Outcome |",
        "|---|---|---|---|---|---:|---:|---|",
    ]
    for c in result["comparisons"]:
        lines.append(
            f"| {c['a']} | {c['b']} | {c['pair']} | {c['stride_a']} / {c['stride_b']} | {c['split']} | "
            f"{c['mean_diff_pp']:+.2f} ± {c['ci95_half_pp']:.2f} | {c['seed_wins_a']}/5 | {c['outcome']} |"
        )
    return "\n".join(lines) + "\n"


def _plot(result: dict, path: Path) -> None:
    shown = [
        "QCNNFS exact",
        "QCNNFS t=2 (paper precision)",
        "LeakyReLU CPNN",
        "Logistic regression",
        "Photonic QCNN s=1, pool 2",
        "Photonic QCNN s=2, pool 2",
        "Majority class",
    ]
    colors = [
        "#2a6fdb",
        "#9bb8ea",
        "#d55e00",
        "#7a5195",
        "#009e73",
        "#66c2a5",
        "#8c8c8c",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, pair in zip(axes, PAIRS):
        rows = [
            r for r in result["systems"] if r["pair"] == pair and r["split"] == "test"
        ]
        xticks = []
        for i, (system, color) in enumerate(zip(shown, colors)):
            group = [r for r in rows if r["system"] == system]
            for j, r in enumerate(group):
                x = i + (j - (len(group) - 1) / 2) * 0.3
                ax.errorbar(
                    x,
                    r["mean_pct"],
                    yerr=r["ci95_half_pct"],
                    fmt="o",
                    color=color,
                    ms=6,
                    capsize=3,
                    lw=1.5,
                )
                if len(group) > 1:
                    ax.annotate(
                        r["stride"],
                        (x, r["mean_pct"] - r["ci95_half_pct"] - 1.5),
                        ha="center",
                        va="top",
                        fontsize=6.5,
                        color="#444444",
                    )
            xticks.append(
                system.replace(" (paper precision)", "\n(paper precision)").replace(
                    ", pool 2", "\npool 2"
                )
            )
        for value in PAPER_TABLE3[pair].values():
            ax.axhline(value, color="#bbbbbb", lw=0.8, ls=":")
        ax.set_xticks(range(len(shown)), xticks, fontsize=7, rotation=30, ha="right")
        ax.set_title(f"Pair {pair}", fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        ax.set_ylim(40, 101)
    axes[0].set_ylabel("full test-pair accuracy (%)\nmean ± 95 % t-CI, 5 seeds")
    fig.suptitle(
        "Table III task: local runs (dotted lines: paper-reported QCNNFS, 128 images). "
        "Photonic = simulated MerLin adaptation",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--qcnnfs", type=Path, required=True, help="Phase 3 S1 sweep directory"
    )
    parser.add_argument(
        "--classical", type=Path, required=True, help="Phase 3 S2b sweep directory"
    )
    parser.add_argument(
        "--photonic", type=Path, required=True, help="merged photonic stride directory"
    )
    parser.add_argument("--out", type=Path, nargs="+", required=True)
    args = parser.parse_args(argv)
    records, timings = _load(args)
    result = build(records, timings)
    incomplete = [r for r in result["systems"] if r["status"] != "COMPLETE"]
    print(f"systems cells: {len(result['systems'])}, incomplete: {len(incomplete)}")
    for out in args.out:
        out.mkdir(parents=True, exist_ok=True)
        (out / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
        (out / "comparison.md").write_text(_markdown(result))
        _plot(result, out / "comparison.png")
    print(_markdown(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
