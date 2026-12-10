"""Phase 5 fair comparison: gate sQNN, MerLin adaptations and classical baselines.

Reads only structured sweep artifacts (``sweep_status.json`` and each run's
``metrics.json``) and writes ``phase5_comparison.json`` and
``phase5_comparison.md`` into ``--results-dir``. The protocol (families, tie
rule, matching) is the one frozen in LOG.md, "Phase 5 Comparison Plan".

Usage, from the repository root::

    .venv/bin/python papers/sqfl_satellite_ground/utils/compare_phase5.py \
        --sweeps-dir papers/sqfl_satellite_ground/outdir/sweeps \
        --results-dir papers/sqfl_satellite_ground/results
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parents[1]
sys.path[:0] = [str(PROJECT_DIR), str(REPO_ROOT), str(PROJECT_DIR / "utils")]

from lib.analysis import paired_comparison  # noqa: E402
from lib.plotting import plot_phase5  # noqa: E402
from paired_statistics import holm_adjust  # noqa: E402

SEEDS = (0, 1, 2, 3, 4)
TIE_TOLERANCE = 0.005
HOLM_ALPHA = 0.05
# The laptop slept between these instants; runs spanning them carry the pause
# in their wall-clock and are excluded from timing (LOG.md, runtime correction).
SLEEP_PAUSE = (
    datetime(2026, 12, 8, 18, 12, tzinfo=timezone.utc),
    datetime(2026, 12, 9, 8, 0, tzinfo=timezone.utc),
)

# name -> (role, provenance/scope label, trainable parameters, matching basis)
SYSTEMS = {
    "gate sQNN Proposed": (
        "paper method (reproduced)",
        "inferred-protocol, gate simulation",
        82,
        "reference",
    ),
    "gate sQNN Quantum FL": (
        "paper baseline (reproduced)",
        "inferred-protocol, gate simulation",
        82,
        "same model",
    ),
    "photonic dual-rail Proposed (unbunched)": (
        "MerLin adaptation (primary)",
        "adaptation, photonic simulation",
        82,
        "same parameter groups",
    ),
    "photonic dual-rail Proposed (fock)": (
        "MerLin adaptation (primary, PNR ablation)",
        "adaptation, photonic simulation",
        82,
        "same parameter groups",
    ),
    "photonic pair-mixing Proposed (fock)": (
        "MerLin adaptation (variant, post-hoc)",
        "adaptation, photonic simulation",
        82,
        "same parameter groups",
    ),
    "SlimMLP w4 (SC/SD)": (
        "fair classical baseline (Phase 1 plan)",
        "inferred-protocol, classical",
        88,
        "parameter count within 10 %",
    ),
    "SlimMLP w4 (single message)": (
        "classical control (Phase 1 plan)",
        "inferred-protocol, classical",
        88,
        "parameter count within 10 %",
    ),
    "linear softmax (lr 0.03)": (
        "simplest classical control",
        "inferred-protocol, classical",
        68,
        "fewer parameters (68)",
    ),
}


def _timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _matches(candidate: dict[str, Any], candidate_filter: dict[str, Any]) -> bool:
    for key, value in candidate_filter.items():
        if value is None:
            if key in candidate:
                return False
        elif candidate.get(key) != value:
            return False
    return True


def load_cell(sweep_dir: Path, candidate_filter: dict[str, Any]) -> dict[str, Any]:
    """Load the per-seed final test accuracy and run minutes of one candidate.

    A filter value of None requires the key to be absent from the candidate.

    Raises
    ------
    ValueError
        If the matching runs are not exactly seeds 0-4, all COMPLETED, with
        finite metrics.
    """
    status = json.loads((sweep_dir / "sweep_status.json").read_text())
    accuracy: dict[int, float] = {}
    minutes: list[float] = []
    for run in status["runs"]:
        if not _matches(run["candidate"], candidate_filter):
            continue
        if run["status"] != "COMPLETED":
            raise ValueError(f"{sweep_dir.name} {run['key']}: status {run['status']}")
        if run["seed"] in accuracy:
            raise ValueError(
                f"{sweep_dir.name}: duplicate seed {run['seed']} for {candidate_filter}"
            )
        value = json.loads((sweep_dir / run["metrics_path"]).read_text())[
            "final_test_accuracy"
        ]
        if not math.isfinite(value):
            raise ValueError(f"{sweep_dir.name} {run['key']}: non-finite accuracy")
        accuracy[run["seed"]] = value
        started, completed = (
            _timestamp(run["started_at"]),
            _timestamp(run["completed_at"]),
        )
        if not (started < SLEEP_PAUSE[1] and completed > SLEEP_PAUSE[0]):
            minutes.append((completed - started).total_seconds() / 60)
    if tuple(sorted(accuracy)) != SEEDS:
        raise ValueError(
            f"{sweep_dir.name}: filter {candidate_filter} gave seeds {sorted(accuracy)}, expected 0-4"
        )
    values = list(accuracy.values())
    return {
        "sweep": sweep_dir.name,
        "filter": candidate_filter,
        "per_seed": accuracy,
        "runs": len(values),
        "expected_runs": len(SEEDS),
        "mean": statistics.mean(values),
        "std": statistics.stdev(values),
        "median_minutes": statistics.median(minutes) if minutes else None,
        "timed_runs": len(minutes),
    }


def cell_filters(sweeps: Path) -> dict[str, dict[str, tuple[Path, dict[str, Any]]]]:
    """Map experiment cell -> system -> (sweep directory, candidate filter)."""
    cells: dict[str, dict[str, tuple[Path, dict[str, Any]]]] = {}
    cells["E2"] = {
        "gate sQNN Proposed": (
            sweeps / "e2_main",
            {
                "config": "configs/e2_proposed_original.json",
                "dataset.image_shape": None,
            },
        ),
        "gate sQNN Quantum FL": (
            sweeps / "e2_main",
            {
                "config": "configs/e2_quantum_fl_original.json",
                "dataset.image_shape": None,
            },
        ),
        "photonic dual-rail Proposed (unbunched)": (
            sweeps / "merlin_e2",
            {
                "config": "configs/e2_proposed_merlin.json",
                "model.computation_space": "unbunched",
            },
        ),
        "photonic dual-rail Proposed (fock)": (
            sweeps / "merlin_e2",
            {
                "config": "configs/e2_proposed_merlin.json",
                "model.computation_space": "fock",
            },
        ),
        "photonic pair-mixing Proposed (fock)": (
            sweeps / "merlin_mixing_e2",
            {"config": "configs/e2_proposed_mixing.json"},
        ),
        "SlimMLP w4 (SC/SD)": (
            sweeps / "e2_main",
            {"config": "configs/e2_classical_slimfl_classical.json"},
        ),
        "linear softmax (lr 0.03)": (
            sweeps / "e2_main",
            {"config": "configs/e2_linear_classical.json", "training.lr": 0.03},
        ),
    }
    for rate in (2.0, 3.0):
        for snr in (10.0, 12.5, 15.0, 17.5, 20.0):
            channel = {
                "channel.threshold_mode": "normalized",
                "channel.normalized_rate": rate,
                "channel.avg_snr_db": snr,
            }
            photonic = {**channel, "channel.power_split": None}
            cells[f"E1 u'={rate:g}, {snr:g} dB"] = {
                "gate sQNN Proposed": (
                    sweeps / "e1_main",
                    {"config": "configs/e1_proposed_original.json", **channel},
                ),
                "gate sQNN Quantum FL": (
                    sweeps / "e1_main",
                    {"config": "configs/e1_quantum_fl_original.json", **channel},
                ),
                "photonic dual-rail Proposed (unbunched)": (
                    sweeps / "merlin_e1",
                    {"config": "configs/e1_proposed_merlin.json", **photonic},
                ),
                "photonic pair-mixing Proposed (fock)": (
                    sweeps / "merlin_mixing_e1",
                    {"config": "configs/e1_proposed_mixing.json", **photonic},
                ),
                "SlimMLP w4 (SC/SD)": (
                    sweeps / "e1_main",
                    {
                        "config": "configs/e1_classical_slimfl_classical.json",
                        "federated.scheme": None,
                        **channel,
                    },
                ),
                "SlimMLP w4 (single message)": (
                    sweeps / "e1_main",
                    {
                        "config": "configs/e1_classical_slimfl_classical.json",
                        "federated.scheme": "single_message",
                        **channel,
                    },
                ),
            }
    for alpha in (0.1, 0.5, 1.0, 10.0):
        literal = {
            "channel.threshold_mode": "literal",
            "dataset.dirichlet_alpha": alpha,
        }
        cells[f"E3 alpha {alpha:g}"] = {
            "gate sQNN Proposed": (
                sweeps / "e3_main",
                {"config": "configs/e3_proposed_original.json", **literal},
            ),
            "gate sQNN Quantum FL": (
                sweeps / "e3_main",
                {"config": "configs/e3_quantum_fl_original.json", **literal},
            ),
            "photonic dual-rail Proposed (unbunched)": (
                sweeps / "merlin_e3",
                {"config": "configs/e3_proposed_merlin.json", **literal},
            ),
            "photonic pair-mixing Proposed (fock)": (
                sweeps / "merlin_mixing_e3",
                {"config": "configs/e3_proposed_mixing.json", **literal},
            ),
            "SlimMLP w4 (SC/SD)": (
                sweeps / "e3_main",
                {"config": "configs/e3_classical_slimfl_classical.json", **literal},
            ),
        }
    return cells


# Families frozen in the Phase 5 plan: (name, [(cell, system A, system B)]).
def families(cells: dict[str, Any]) -> list[tuple[str, list[tuple[str, str, str]]]]:
    e2 = [
        ("E2", a, b)
        for a in (
            "gate sQNN Proposed",
            "photonic dual-rail Proposed (unbunched)",
            "photonic dual-rail Proposed (fock)",
            "photonic pair-mixing Proposed (fock)",
        )
        for b in ("SlimMLP w4 (SC/SD)", "linear softmax (lr 0.03)")
    ]
    photonic = (
        "photonic dual-rail Proposed (unbunched)",
        "photonic pair-mixing Proposed (fock)",
    )
    e1 = [
        (cell, a, "SlimMLP w4 (SC/SD)")
        for cell in cells
        if cell.startswith("E1")
        for a in photonic
    ]
    e3 = [
        (cell, a, "SlimMLP w4 (SC/SD)")
        for cell in cells
        if cell.startswith("E3")
        for a in photonic
    ]
    return [
        ("F-C2 (E2): Proposed - classical", e2),
        ("F-C1 (E1): photonic Proposed - classical SC/SD", e1),
        ("F-C3 (E3): photonic Proposed - classical", e3),
    ]


def verdict(difference: float, holm_p: float) -> str:
    if holm_p >= HOLM_ALPHA or abs(difference) < TIE_TOLERANCE:
        return "no clear separation"
    return "A higher" if difference > 0 else "B higher"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweeps-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()

    filters = cell_filters(args.sweeps_dir)
    cells = {
        cell: {system: load_cell(*spec) for system, spec in systems.items()}
        for cell, systems in filters.items()
    }

    family_results = []
    for name, comparisons in families(cells):
        stats = [
            paired_comparison(cells[c][a]["per_seed"], cells[c][b]["per_seed"])
            for c, a, b in comparisons
        ]
        holm = holm_adjust([s["t_pvalue"] for s in stats])
        rows = [
            {
                "cell": c,
                "a": a,
                "b": b,
                **s,
                "t_pvalue_holm": h,
                "verdict": verdict(s["mean_difference"], h),
            }
            for (c, a, b), s, h in zip(comparisons, stats, holm, strict=True)
        ]
        family_results.append({"family": name, "rows": rows})

    total_runs = sum(
        cell["runs"] for systems in cells.values() for cell in systems.values()
    )
    expected_runs = sum(
        cell["expected_runs"] for systems in cells.values() for cell in systems.values()
    )
    output = {
        "protocol": "LOG.md, Phase 5 Comparison Plan",
        "metric": "final_test_accuracy (round 100), maximised; mean and sample std over seeds 0-4",
        "tie_rule": f"no clear separation if Holm p >= {HOLM_ALPHA} or |diff| < {TIE_TOLERANCE}",
        "systems": {
            name: dict(
                zip(("role", "scope", "parameters", "matching"), info, strict=True)
            )
            for name, info in SYSTEMS.items()
        },
        "runs_included": total_runs,
        "runs_expected": expected_runs,
        "cells": {
            cell: {
                system: {k: v for k, v in data.items() if k != "filter"}
                for system, data in systems.items()
            }
            for cell, systems in cells.items()
        },
        "families": family_results,
    }
    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "phase5_comparison.json").write_text(
        json.dumps(output, indent=2, default=str)
    )
    (args.results_dir / "phase5_comparison.md").write_text(render_markdown(output))
    for path in plot_phase5(
        args.results_dir / "phase5_comparison.json", [args.results_dir]
    ):
        print(path)
    print(f"runs included {total_runs} / expected {expected_runs}")
    print(args.results_dir / "phase5_comparison.md")


def render_markdown(output: dict[str, Any]) -> str:
    lines = [
        "# Phase 5 comparison",
        "",
        "Generated by `utils/compare_phase5.py` from sweep artifacts; protocol in LOG.md (Phase 5 Comparison "
        "Plan). All values are locally executed simulations (no paper-reported values here). Metric: "
        f"{output['metric']}. Tie rule: {output['tie_rule']}. Runs included: {output['runs_included']} / "
        f"{output['runs_expected']}.",
        "",
        "## Systems",
        "",
        "| System | Role | Scope | Parameters | Matching basis |",
        "|---|---|---|---:|---|",
    ]
    for name, info in output["systems"].items():
        lines.append(
            f"| {name} | {info['role']} | {info['scope']} | {info['parameters']} | {info['matching']} |"
        )
    lines += [
        "",
        "## Per-cell results",
        "",
        "| Cell | System | Sweep | Runs | Mean | Std | Median min/run (timed runs) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for cell, systems in output["cells"].items():
        for system, data in systems.items():
            minutes = (
                "n/a"
                if data["median_minutes"] is None
                else f"{data['median_minutes']:.2f}"
            )
            lines.append(
                f"| {cell} | {system} | {data['sweep']} | {data['runs']}/{data['expected_runs']} | "
                f"{data['mean']:.4f} | {data['std']:.4f} | {minutes} ({data['timed_runs']}) |"
            )
    for family in output["families"]:
        lines += [
            "",
            f"## {family['family']}",
            "",
            "| Cell | A | B | Diff (A - B) | Std diff | t p | Holm | Wilcoxon p | Verdict |",
            "|---|---|---|---:|---:|---:|---:|---:|---|",
        ]
        for row in family["rows"]:
            lines.append(
                f"| {row['cell']} | {row['a']} | {row['b']} | {row['mean_difference']:+.4f} | "
                f"{row['std_difference']:.4f} | {row['t_pvalue']:.3g} | {row['t_pvalue_holm']:.3g} | "
                f"{row['wilcoxon_pvalue']:.3g} | {row['verdict']} |"
            )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
