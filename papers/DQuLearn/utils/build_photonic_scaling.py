"""Build the worker-scaling table of the MerLin workload by circuit size.

Reads every run of ``sweep_worker_scaling_merlin_photons`` through its
``sweep_status.json`` and the qubit cells of ``results/worker_scaling.json``,
then writes ``photonic_worker_scaling.{json,md}``. Rules fixed before the runs:
a ratio of epoch times differs from 1 when ``|mean - 1| > 2 std`` (paired by
seed), and the MerLin saving with 4 workers matches the qubit one (5 and 7
qubits, 1 layer) when the two lie within 10 points.

Usage, from the repository root::

    python papers/DQuLearn/utils/build_photonic_scaling.py \
        --sweeps papers/DQuLearn/outdir --results papers/DQuLearn/results
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

from build_photonic_results import _runs
from scipy import stats

WORKERS = (1, 2, 4)
PHOTONS = (2, 3, 4)  # counterparts of QuClassi's 5, 7 and 9 qubits
QUBIT_COUNTERPART = {2: 5, 3: 7, 4: 9}
QUBIT_RUNS = {5, 7}  # qubit worker-scaling sweeps that exist (1 layer is compared)
SEEDS = (0, 1, 2)
MATCH_POINTS = 10.0


def _mean_std(values: list[float]) -> dict:
    return {
        "mean": statistics.mean(values),
        "std": statistics.stdev(values),
        "by_seed": values,
    }


def _paired_ratio(candidate: list[float], reference: list[float]) -> dict:
    ratios = [c / r for c, r in zip(candidate, reference, strict=True)]
    mean, std = statistics.mean(ratios), statistics.stdev(ratios)
    half = stats.t.ppf(0.975, len(ratios) - 1) * std / math.sqrt(len(ratios))
    return {
        "ratios": ratios,
        "mean": mean,
        "std": std,
        "ci95": [mean - half, mean + half],
        "differs_from_1": abs(mean - 1) > 2 * std,
    }


def build(sweeps_dir: Path, results_dir: Path) -> dict:
    runs = _runs(sweeps_dir / "sweep_worker_scaling_merlin_photons")
    cells: dict[tuple[int, int], dict[int, dict]] = {}
    budgets: dict[int, int] = {}
    for by_seed in runs.values():
        for seed, (labels, metrics) in by_seed.items():
            key = (labels["workers"], labels["photons"])
            if (
                metrics["workload"] != "merlin"
                or metrics["qubits"] != (QUBIT_COUNTERPART[key[1]])
            ):
                raise ValueError(f"worker_scaling_merlin_photons: unexpected run {key}")
            budgets[key[1]] = metrics["circuit_budget"]
            cells.setdefault(key, {})[seed] = metrics
    expected = {(w, p) for w in WORKERS for p in PHOTONS}
    if set(cells) != expected or any(set(c) != set(SEEDS) for c in cells.values()):
        raise ValueError("worker_scaling_merlin_photons: missing or extra runs")
    qubit = json.loads((results_dir / "worker_scaling.json").read_text())["cells"]

    table = []
    for photons in PHOTONS:
        epoch = {
            w: [cells[(w, photons)][s]["epoch_seconds"] for s in SEEDS] for w in WORKERS
        }
        rate = {
            w: [cells[(w, photons)][s]["circuits_per_second"] for s in SEEDS]
            for w in WORKERS
        }
        ratio_4 = _paired_ratio(epoch[4], epoch[1])
        saving = 100 * (1 - ratio_4["mean"])
        qubits = QUBIT_COUNTERPART[photons]
        if qubits in QUBIT_RUNS:
            qubit_ratio = qubit[f"{qubits}q/manager_per_circuit/L1"]["ratio_4_vs_1"]
            qubit_saving = 100 * (1 - qubit_ratio["mean"])
            matches = abs(saving - qubit_saving) <= MATCH_POINTS
        else:
            qubit_saving, matches = None, None
        table.append(
            {
                "photons": photons,
                "modes": 2 * photons,
                "qubit_counterpart": qubits,
                "circuits_per_epoch": budgets[photons],
                "epoch_seconds": {w: _mean_std(epoch[w]) for w in WORKERS},
                "circuits_per_second": {w: _mean_std(rate[w]) for w in WORKERS},
                "ratio_2_vs_1": _paired_ratio(epoch[2], epoch[1]),
                "ratio_4_vs_1": ratio_4,
                "saving_4_vs_1_percent": saving,
                "qubit_saving_4_vs_1_percent": qubit_saving,
                "matches_qubit": matches,
            }
        )
    return {
        "sweep": "worker_scaling_merlin_photons",
        "scope": "extension, simulation only: MerLin workers on one laptop, 3 seeds",
        "runs": sum(len(by_seed) for by_seed in runs.values()),
        "cells": table,
    }


def _markdown(result: dict) -> str:
    lines = [
        "# MerLin workload: worker scaling by circuit size (Fig. 5 analogue)",
        "",
        f"Scope: {result['scope']}. DQuLearn manager, one client, one epoch of 60 "
        "training samples; the photonic model with 2, 3 and 4 photons in 4, 6 and 8 modes "
        "(counterparts of QuClassi's 5, 7 and 9 qubits), two-point rule, exact "
        f"probabilities. Runs: {result['runs']}/27.",
        "",
        "Epoch time (s), mean ± std over 3 seeds; saving = 1 − (4-worker / 1-worker "
        "time), paired by seed, with 95% interval; qubit saving from `worker_scaling.md` "
        "at the counterpart width, 1 layer:",
        "",
        "| Photons, modes | Circuits per epoch | 1 worker | 2 workers | 4 workers "
        "| Saving, 4 workers | Qubit saving | Within 10 points |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for cell in result["cells"]:
        times = " | ".join(
            f"{cell['epoch_seconds'][w]['mean']:.2f} ± {cell['epoch_seconds'][w]['std']:.2f}"
            for w in WORKERS
        )
        low, high = (100 * (1 - x) for x in reversed(cell["ratio_4_vs_1"]["ci95"]))
        if cell["qubit_saving_4_vs_1_percent"] is None:
            qubit, match = "— (no 9-qubit run)", "—"
        else:
            qubit = f"{cell['qubit_saving_4_vs_1_percent']:.1f}%"
            match = "yes" if cell["matches_qubit"] else "no"
        lines.append(
            f"| {cell['photons']}, {cell['modes']} | {cell['circuits_per_epoch']:,} | {times} "
            f"| {cell['saving_4_vs_1_percent']:.1f}% [{low:.1f}, {high:.1f}] "
            f"| {qubit} | {match} |"
        )
    lines += [
        "",
        "Circuits per second, mean over 3 seeds (1, 2, 4 workers): "
        + "; ".join(
            f"{cell['photons']} photons: "
            + ", ".join(
                f"{cell['circuits_per_second'][w]['mean']:.0f}" for w in WORKERS
            )
            for cell in result["cells"]
        )
        + ".",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweeps", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.sweeps, args.results)
    (args.results / "photonic_worker_scaling.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    (args.results / "photonic_worker_scaling.md").write_text(
        _markdown(result), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
