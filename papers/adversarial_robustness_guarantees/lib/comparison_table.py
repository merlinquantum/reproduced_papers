"""Phase 05 comparison table: aggregate E14 records and apply the frozen decision rule.

Everything here reads structured artifacts (``sweep_status.json``,
``config_snapshot.json``, ``metrics.json``); nothing is parsed from logs. The
protocol (metric, aggregation, tie tolerance, deep cells, outcome rule) is the
one frozen in LOG.md, "Phase 5 Comparison Plan — 2026-11-30T10:39:05Z".
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

PAPER_FIG2D_LARGE_DEPTH = {6: 0.9, 8: 0.8, 10: 0.75, 12: 0.7}
"""Fig. 2d large-depth success read from the plot (LOG.md Experiment Inventory)."""


def targeted_epsilons(record: dict[str, Any]) -> list[str]:
    """Targeted-attack radii present in a record, in increasing order."""
    return sorted(record["targeted_flip_fraction"], key=float)


def model_kind(name: str) -> str:
    """``mlp_h40`` -> ``mlp``; other model names are their own kind."""
    return "mlp" if name.startswith("mlp_h") else name


def system_label(family: str, match_to: str | None) -> str:
    """Row label: Q, P, C (matched to Q) or C-P (matched to P)."""
    if family == "quantum":
        return "Q"
    if family == "photonic":
        return "P"
    if family == "classical":
        return {"quantum": "C", "photonic": "C-P"}[match_to]
    raise ValueError(f"Unknown family '{family}'")


def tie_tolerance(std_a: float, std_b: float) -> float:
    """Frozen tie tolerance ``max(0.05, 2 sqrt((s_A^2 + s_B^2) / 2))``."""
    return max(0.05, 2 * math.sqrt((std_a**2 + std_b**2) / 2))


def deep_depths(family: str, n_features: int, depths: list[int]) -> list[int]:
    """Deep cells (depth >= 2n) of the frozen decision rule."""
    return [depth for depth in depths if depth >= 2 * n_features]


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def load_e14_sweep(sweep_dir: Path) -> dict[str, Any]:
    """Read every run of an E14 sweep and check coverage and validity.

    Returns
    -------
    dict
        ``records`` (accepted, validated records with ``system`` added),
        ``runs`` (per-run status, expected and observed record counts,
        wall-clock), ``excluded`` (classifiers rejected by the restart rule)
        and ``problems`` (every coverage or validity failure found).
    """
    sweep_dir = Path(sweep_dir)
    status = json.loads((sweep_dir / "sweep_status.json").read_text())
    problems: list[str] = []
    records: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    runs: list[dict[str, Any]] = []
    seen: set[tuple] = set()
    for entry in status["runs"]:
        label = entry["label"]
        if entry["status"] != "COMPLETED":
            problems.append(f"run {label}: status {entry['status']}")
            runs.append({"label": label, "status": entry["status"]})
            continue
        run_dir = sweep_dir / entry["run_dir"]
        run_status = json.loads((run_dir / "run_status.json").read_text())
        config = json.loads((run_dir / "config_snapshot.json").read_text())
        metrics = json.loads((run_dir / "metrics.json").read_text())
        experiment = config["experiment"]
        family = experiment["model_family"]
        match_to = experiment.get("match_to") if family == "classical" else None
        system = system_label(family, match_to)
        models_per_cell = 2 if family == "classical" else 1
        expected = (
            len(experiment["depths"])
            * len(experiment["classifier_seeds"])
            * models_per_cell
        )
        observed = len(metrics["records"])
        if observed != expected:
            problems.append(f"run {label}: {observed} records, expected {expected}")
        for record in metrics["records"]:
            key = (
                system,
                model_kind(record["model"]),
                record["n_features"],
                record["depth"],
                record["seed"],
            )
            if key in seen:
                problems.append(f"duplicate record {key}")
                continue
            seen.add(key)
            if not record["accepted"]:
                excluded.append({"system": system, **record})
                continue
            values = [
                record["s_univ"],
                record["random_shift_success_mean"],
                record["accuracy"]["test"],
                *record["targeted_flip_fraction"].values(),
                *(attack["test_success"] for attack in record["attacks"].values()),
            ]
            if not all(_finite(value) for value in values):
                problems.append(f"non-finite value in record {key}")
                continue
            records.append({"system": system, **record})
        runs.append(
            {
                "label": label,
                "system": system,
                "n_features": int(config["n_qubits"]),
                "status": run_status["status"],
                "device": config["device"],
                "expected_records": expected,
                "observed_records": observed,
                "started_at": run_status["started_at"],
                "completed_at": run_status["completed_at"],
                "train_seconds": sum(r["seconds"]["train"] for r in metrics["records"]),
                "attack_seconds": sum(
                    r["seconds"]["attack"] for r in metrics["records"]
                ),
                "code": run_status["code"],
            }
        )
    expected_runs = int(status["expected_runs"])
    if len(status["runs"]) != expected_runs:
        problems.append(
            f"sweep lists {len(status['runs'])} runs, expected {expected_runs}"
        )
    return {
        "sweep_status": status["status"],
        "records": records,
        "runs": runs,
        "excluded": excluded,
        "problems": problems,
    }


def _mean_std(values: list[float]) -> tuple[float, float]:
    return mean(values), (stdev(values) if len(values) > 1 else 0.0)


def _seed_mean(group: list[dict[str, Any]], getter) -> float:
    return mean(getter(record) for record in group)


def _best_attack(record: dict[str, Any], prefix: str) -> float:
    """Highest test success among a record's trained attacks with this objective."""
    return max(
        attack["test_success"]
        for name, attack in record["attacks"].items()
        if name.startswith(prefix)
    )


def aggregate(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mean and sample std over classifier seeds per (system, model kind, n, depth)."""
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[
            (
                record["system"],
                model_kind(record["model"]),
                record["n_features"],
                record["depth"],
            )
        ].append(record)
    rows = []
    for (system, kind, n_features, depth), group in sorted(groups.items()):
        s_univ_mean, s_univ_std = _mean_std([record["s_univ"] for record in group])
        rows.append(
            {
                "system": system,
                "model": kind,
                "n_features": n_features,
                "depth": depth,
                "seeds": sorted(record["seed"] for record in group),
                "parameters": sorted({record["parameters"] for record in group}),
                "s_univ_mean": s_univ_mean,
                "s_univ_std": s_univ_std,
                "test_accuracy_mean": _seed_mean(
                    group, lambda r: r["accuracy"]["test"]
                ),
                "flip_cross_entropy_best_mean": _seed_mean(
                    group, lambda r: _best_attack(r, "flip_cross_entropy")
                ),
                "mean_flip_probability_best_mean": _seed_mean(
                    group, lambda r: _best_attack(r, "mean_flip_probability")
                ),
                "grid_mean": _seed_mean(
                    group, lambda r: r["attacks"]["grid"]["test_success"]
                ),
                "random_shift_mean": _seed_mean(
                    group, lambda r: r["random_shift_success_mean"]
                ),
                "strongest_attacks": sorted(
                    {record["strongest_attack"].rsplit("_", 1)[0] for record in group}
                ),
                "targeted_mean": {
                    epsilon: _seed_mean(
                        group, lambda r, e=epsilon: r["targeted_flip_fraction"][e]
                    )
                    for epsilon in targeted_epsilons(group[0])
                },
                "test_margin_median_mean": _seed_mean(
                    group, lambda r: r["test_margin_median"]
                ),
                "attempts_max": max(record["attempts"] for record in group),
                "seconds_mean": {
                    part: mean(record["seconds"][part] for record in group)
                    for part in ("train", "attack")
                },
            }
        )
    return rows


def decide(
    rows: list[dict[str, Any]], arm: str, reference: str, n_values: list[int]
) -> dict[str, Any]:
    """Apply the frozen CC2 rule to ``arm`` (Q or P) against classical ``reference``.

    Returns the per-cell verdicts and the pooled outcome
    (``SUPPORTED``, ``UNSUPPORTED``, ``PARTIALLY_SUPPORTED`` or ``UNRESOLVED``).
    """
    index = {(r["system"], r["model"], r["n_features"], r["depth"]): r for r in rows}
    family = "photonic" if arm == "P" else "quantum"
    cells = []
    for n_features in n_values:
        depths = sorted(
            {
                r["depth"]
                for r in rows
                if r["system"] == arm and r["n_features"] == n_features
            }
        )
        for depth in deep_depths(family, n_features, depths):
            quantum = index.get((arm, family, n_features, depth))
            if quantum is None:
                continue
            verdicts = {}
            for model in ("logistic", "mlp"):
                classical = index.get((reference, model, n_features, depth))
                if classical is None:
                    verdicts[model] = "MISSING"
                    continue
                delta = tie_tolerance(quantum["s_univ_std"], classical["s_univ_std"])
                difference = quantum["s_univ_mean"] - classical["s_univ_mean"]
                verdicts[model] = (
                    "more_robust"
                    if difference < -delta
                    else "less_robust"
                    if difference > delta
                    else "tie"
                )
                verdicts[f"{model}_difference"] = difference
                verdicts[f"{model}_tolerance"] = delta
            cells.append({"n_features": n_features, "depth": depth, **verdicts})
    total = len(cells)

    def share(predicate):
        return sum(1 for cell in cells if predicate(cell)) / total if total else 0.0

    more_than_both = share(
        lambda c: c.get("logistic") == "more_robust" and c.get("mlp") == "more_robust"
    )
    less_than_both = share(
        lambda c: c.get("logistic") == "less_robust" and c.get("mlp") == "less_robust"
    )
    more_than_one = share(lambda c: "more_robust" in (c.get("logistic"), c.get("mlp")))
    missing = any("MISSING" in (c.get("logistic"), c.get("mlp")) for c in cells)
    if total == 0 or missing:
        outcome = "UNRESOLVED"
    elif more_than_both >= 2 / 3:
        outcome = "SUPPORTED"
    elif less_than_both >= 2 / 3:
        outcome = "UNSUPPORTED"
    elif more_than_one >= 2 / 3:
        outcome = "PARTIALLY_SUPPORTED"
    else:
        outcome = "UNRESOLVED"
    return {
        "arm": arm,
        "reference": reference,
        "deep_cells": cells,
        "share_more_robust_than_both": more_than_both,
        "share_less_robust_than_both": less_than_both,
        "share_more_robust_than_one": more_than_one,
        "outcome": outcome,
    }


def context_rows(sweeps_root: Path) -> list[dict[str, Any]]:
    """Product-U3 / U(2) attack results from Phases 03-04 (different attack set).

    Read from E10 Haar-start, E10 flip-probability and E12 metrics. They are
    context for CC1, not part of the matched comparison.
    """
    rows = []
    sweeps_root = Path(sweeps_root)
    sources = [
        (
            "E10 Haar start, product U3 (Phase 03)",
            "e10_haar_init_n6_*/*/run_*/metrics.json",
        ),
        (
            "E10 Haar start, product U3 (Phase 03)",
            "e10_haar_init_gpu_*/*/run_*/metrics.json",
        ),
        (
            "E10 Haar start, product U3, flip-probability run (Phase 03)",
            "e10_flip_probability_gpu_*/*/run_*/metrics.json",
        ),
        (
            "E12 MerLin mesh, per-pair U(2) (Phase 04)",
            "photonic_merlin_gpu_*/e12_*/run_*/metrics.json",
        ),
    ]
    for source, pattern in sources:
        for path in sorted(sweeps_root.glob(pattern)):
            metrics = json.loads(path.read_text())
            deepest = max(record["depth"] for record in metrics["records"])
            for record in metrics["records"]:
                if record["depth"] != deepest:
                    continue
                rows.append(
                    {
                        "source": source,
                        "path": str(path.relative_to(sweeps_root.parent.parent)),
                        "n_features": metrics["n_qubits"],
                        "depth": deepest,
                        "seed": record["seed"],
                        "test_accuracy": record["accuracy"]["test"],
                        "sign_flip_success": record["attack_success_mean"],
                        "flip_probability": record.get("attack_flip_probability_mean"),
                        "paper_fig2d_large_depth": PAPER_FIG2D_LARGE_DEPTH.get(
                            metrics["n_qubits"]
                        )
                        if source.startswith("E10")
                        else None,
                    }
                )
    return rows


def build_comparison(e14_sweep_dir: Path, sweeps_root: Path) -> dict[str, Any]:
    """Full Phase 05 comparison: coverage, aggregated rows, decisions, context."""
    loaded = load_e14_sweep(e14_sweep_dir)
    rows = aggregate(loaded["records"])
    quantum_n = sorted({r["n_features"] for r in rows if r["system"] == "Q"})
    photonic_n = sorted({r["n_features"] for r in rows if r["system"] == "P"})
    complete = not loaded["problems"] and loaded["sweep_status"] == "COMPLETED"
    return {
        "e14_sweep_dir": str(e14_sweep_dir),
        "coverage": {
            "sweep_status": loaded["sweep_status"],
            "complete": complete,
            "problems": loaded["problems"],
            "accepted_records": len(loaded["records"]),
            "excluded_classifiers": [
                {
                    key: record[key]
                    for key in (
                        "system",
                        "model",
                        "n_features",
                        "depth",
                        "seed",
                        "attempts",
                    )
                }
                | {"validation_accuracy": record["accuracy"]["validation"]}
                for record in loaded["excluded"]
            ],
        },
        "runs": loaded["runs"],
        "rows": rows,
        "decisions": {
            "Q_vs_C": decide(rows, "Q", "C", quantum_n),
            "P_vs_C-P": decide(rows, "P", "C-P", photonic_n),
        },
        "context": context_rows(sweeps_root),
    }


def markdown_tables(comparison: dict[str, Any]) -> str:
    """Render the comparison as Markdown (full-precision values rounded only here)."""
    lines = [
        "# Phase 05 fair comparison (E14) - generated by utils/compare_fair_baseline.py",
        "",
        f"Sweep: `{comparison['e14_sweep_dir']}`; status {comparison['coverage']['sweep_status']}; "
        f"{'COMPLETE' if comparison['coverage']['complete'] else 'PARTIAL'}; "
        f"accepted classifiers {comparison['coverage']['accepted_records']}; "
        f"excluded {len(comparison['coverage']['excluded_classifiers'])}; "
        f"problems: {comparison['coverage']['problems'] or 'none'}.",
        "",
        "Scope: simulated, MNIST 0/1, 3 classifier seeds, n = 6, 8, 10 (n = 12 not run); "
        "P is the MerLin adaptation (6 photons, 12 modes), not the paper's model.",
        "",
        "## Matched universal attack (S_univ, test, lower = more robust)",
        "",
        "| System | Model | n | Depth | Params | Seeds | Test acc. | S_univ mean | S_univ std | U-CE best | U-FP best | Grid | Random shift | Strongest | Train s | Attack s |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for row in comparison["rows"]:
        lines.append(
            f"| {row['system']} | {row['model']} | {row['n_features']} | {row['depth']} | "
            f"{'/'.join(map(str, row['parameters']))} | {len(row['seeds'])} | "
            f"{row['test_accuracy_mean']:.3f} | {row['s_univ_mean']:.3f} | {row['s_univ_std']:.3f} | "
            f"{row['flip_cross_entropy_best_mean']:.3f} | {row['mean_flip_probability_best_mean']:.3f} | "
            f"{row['grid_mean']:.3f} | {row['random_shift_mean']:.3f} | "
            f"{', '.join(row['strongest_attacks'])} | {row['seconds_mean']['train']:.0f} | "
            f"{row['seconds_mean']['attack']:.0f} |"
        )
    epsilons = (
        list(comparison["rows"][0]["targeted_mean"]) if comparison["rows"] else []
    )
    lines += [
        "",
        "## Targeted L_inf PGD (fraction of the fixed test subset flipped)",
        "",
        "| System | Model | n | Depth | "
        + " | ".join(f"eps {e}" for e in epsilons)
        + " | median abs(y) |",
        "|---|---|---:|---:|" + "---:|" * (len(epsilons) + 1),
    ]
    for row in comparison["rows"]:
        lines.append(
            f"| {row['system']} | {row['model']} | {row['n_features']} | {row['depth']} | "
            + " | ".join(f"{row['targeted_mean'][e]:.3f}" for e in epsilons)
            + f" | {row['test_margin_median_mean']:.3f} |"
        )
    for name, decision in comparison["decisions"].items():
        lines += [
            "",
            f"## Decision {name}: {decision['outcome']}",
            "",
            f"Share of deep cells where {decision['arm']} is more robust than both classical models: "
            f"{decision['share_more_robust_than_both']:.2f}; less robust than both: "
            f"{decision['share_less_robust_than_both']:.2f}; more robust than at least one: "
            f"{decision['share_more_robust_than_one']:.2f}.",
            "",
            "| n | Depth | vs logistic | diff | tol | vs MLP | diff | tol |",
            "|---:|---:|---|---:|---:|---|---:|---:|",
        ]
        for cell in decision["deep_cells"]:
            lines.append(
                f"| {cell['n_features']} | {cell['depth']} | {cell.get('logistic')} | "
                f"{cell.get('logistic_difference', float('nan')):+.3f} | {cell.get('logistic_tolerance', float('nan')):.3f} | "
                f"{cell.get('mlp')} | {cell.get('mlp_difference', float('nan')):+.3f} | {cell.get('mlp_tolerance', float('nan')):.3f} |"
            )
    lines += [
        "",
        "## Wall-clock per run",
        "",
        "| Run | System | n | Device | Started | Completed | Train s (sum) | Attack s (sum) | Records |",
        "|---|---|---:|---|---|---|---:|---:|---|",
    ]
    for run in comparison["runs"]:
        if "system" not in run:
            lines.append(
                f"| {run['label']} | - | - | - | - | - | - | - | {run['status']} |"
            )
            continue
        lines.append(
            f"| {run['label']} | {run['system']} | {run['n_features']} | {run['device']} | "
            f"{run['started_at']} | {run['completed_at']} | {run['train_seconds']:.0f} | "
            f"{run['attack_seconds']:.0f} | {run['observed_records']}/{run['expected_records']} |"
        )
    lines += [
        "",
        "## Context: Phase 03-04 product attacks (different attack set; INCOMPARABLE with S_univ)",
        "",
        "| Source | n | Depth | Seed | Test acc. | Sign flip | Flip probability | Paper Fig. 2d (plot reading) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in comparison["context"]:
        flip_probability = row["flip_probability"]
        paper = row["paper_fig2d_large_depth"]
        lines.append(
            f"| {row['source']} | {row['n_features']} | {row['depth']} | {row['seed']} | "
            f"{row['test_accuracy']:.3f} | {row['sign_flip_success']:.3f} | "
            f"{'-' if flip_probability is None else f'{flip_probability:.3f}'} | "
            f"{'-' if paper is None else f'about {paper}'} |"
        )
    if comparison["coverage"]["excluded_classifiers"]:
        lines += [
            "",
            "## Excluded classifiers (restart rule, validation accuracy < 0.90)",
            "",
        ]
        for item in comparison["coverage"]["excluded_classifiers"]:
            lines.append(f"- {item}")
    return "\n".join(lines) + "\n"
