"""Phase 5 fair comparison: one table and figure from the final sweeps.

Reads only structured artifacts (each sweep's ``sweep_status.json``, each run's
``metrics.json`` and ``run_status.json``) of the four final E1 sweeps, applies the
outcome rules frozen in ``LOG.md`` (Phase 5 Comparison Plan and its amendment)
and writes ``comparison_e1.json``, ``comparison_e1.csv`` and
``fair_comparison_e1.png`` to ``results/``.

Usage: ``python utils/compare_fair.py``.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parents[1]
SWEEPS = PROJECT_DIR / "outdir" / "sweeps"
SEEDS = [0, 1, 2, 3, 4]
COST_TARGET = "0.2"
# Frozen outcome rules (LOG.md, Phase 5 Comparison Plan).
ACCURACY_MARGIN_POINTS = 0.5
ALPHA_BONFERRONI = 0.05 / 3
# Host sleep interval (LOG.md interruption note): runs overlapping it are
# excluded from wall-clock statistics only.
SLEEP_START = datetime.fromisoformat("2026-12-11T00:11:25+00:00")
SLEEP_END = datetime.fromisoformat("2026-12-11T08:05:11+00:00")
SYSTEMS = {
    "gate_federated": {
        "sweep": "final_e1",
        "role": "paper method and reproduced paper baselines",
        "provenance": "local run (Phase 3)",
        "scope": "inferred-protocol, preliminary",
        "optimizers": ["fqngd", "sgd", "adagrad", "adam"],
    },
    "gate_centralized": {
        "sweep": "final_central_e1",
        "role": "centralized control (1 client)",
        "provenance": "local run (Phase 5)",
        "scope": "inferred-protocol, preliminary, control",
        "optimizers": ["fqngd", "sgd", "adagrad", "adam"],
    },
    "merlin_federated": {
        "sweep": "final_merlin_e1",
        "role": "photonic ADAPTATION (not a reproduction)",
        "provenance": "local run (Phase 4), MerLin simulator",
        "scope": "adaptation, reduced scope (E1), preliminary",
        "optimizers": ["fqngd", "sgd", "adagrad", "adam"],
    },
    "classical_mlp": {
        "sweep": "final_classical_e1",
        "role": "parameter-matched classical control (MLP 8-9-2)",
        "provenance": "local run (Phase 5)",
        "scope": "control, preliminary",
        "optimizers": ["sgd", "adagrad", "adam"],
    },
}
CLASSICAL_REFERENCE = ("classical_mlp", "adam")  # amendment: best validation optimizer
PAPER_E1 = {"sgd": 98.48, "adagrad": 98.81, "adam": 98.87, "fqngd": 99.32}


def _parse_time(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp.replace("Z", "+00:00"))


def load_system(sweep_id: str) -> dict:
    """Return ``{optimizer: {seed: record}}`` for a completed final sweep.

    Raises
    ------
    RuntimeError
        If the sweep is not COMPLETED, a run is not COMPLETED, a seed is
        duplicated or a metric is not finite.
    """
    sweep_dir = SWEEPS / sweep_id
    status = json.loads((sweep_dir / "sweep_status.json").read_text())
    if status["status"] != "COMPLETED":
        raise RuntimeError(f"{sweep_id} is {status['status']}")
    records: dict = {}
    for run in status["runs"]:
        if run["status"] != "COMPLETED":
            raise RuntimeError(f"{run['run_id']} is {run['status']}")
        metrics = json.loads((sweep_dir / run["metrics_path"]).read_text())
        run_status = json.loads((sweep_dir / run["run_status"]).read_text())
        accuracy = metrics["final"]["test"]["accuracy"]
        if not np.isfinite(accuracy):
            raise RuntimeError(f"{run['run_id']} has a non-finite test accuracy")
        optimizer, seed = run["candidate"]["optimizer"], run["seed"]
        if seed in records.get(optimizer, {}):
            raise RuntimeError(f"duplicate {optimizer} seed {seed} in {sweep_id}")
        started = _parse_time(run_status["started_at"])
        completed = _parse_time(run_status["completed_at"])
        resources = metrics["resources"]
        circuits = resources["gradient_circuits_per_client_step"]
        metric_circuits = resources["metric_circuits_per_client_step"]
        records.setdefault(optimizer, {})[seed] = {
            "lr": run["candidate"]["lr"],
            "test_accuracy": 100.0 * accuracy,
            "train_accuracy": 100.0 * metrics["final"]["train"]["accuracy"],
            "steps_to_target": metrics["steps_to_cost_target"][COST_TARGET],
            "bytes_per_round": resources["bytes_per_round"],
            "parameters": resources["parameters"],
            "circuits_per_client_step": None
            if circuits is None
            else circuits + (metric_circuits or 0),
            "metric_circuits_unavailable": circuits is not None
            and metric_circuits is None,
            "seconds": metrics["seconds"],
            "timing_excluded": started < SLEEP_END and completed > SLEEP_START,
        }
    return records


def _paired(a: list, b: list) -> dict:
    diff = np.array(a, dtype=float) - np.array(b, dtype=float)
    result = {"mean_diff": float(diff.mean()), "std_diff": float(diff.std(ddof=1))}
    result["paired_t_p"] = (
        float(stats.ttest_rel(a, b).pvalue) if np.any(diff != 0) else 1.0
    )
    return result


def summarize_system(records: dict) -> dict:
    """Per-optimizer aggregate rows for one system."""
    rows = {}
    for optimizer, by_seed in records.items():
        seeds = sorted(by_seed)
        acc = np.array([by_seed[s]["test_accuracy"] for s in seeds])
        steps = [by_seed[s]["steps_to_target"] for s in seeds]
        reached = [s for s in steps if s is not None]
        timed = [
            by_seed[s]["seconds"] for s in seeds if not by_seed[s]["timing_excluded"]
        ]
        first = by_seed[seeds[0]]
        rows[optimizer] = {
            "lr": first["lr"],
            "successful_runs": len(seeds),
            "expected_runs": len(SEEDS),
            "test_accuracy_mean": float(acc.mean()),
            "test_accuracy_std": float(acc.std(ddof=1)),
            "train_accuracy_mean": float(
                np.mean([by_seed[s]["train_accuracy"] for s in seeds])
            ),
            "target_reached_seeds": len(reached),
            "median_steps_to_target": float(np.median(reached)) if reached else None,
            "parameters": first["parameters"],
            "bytes_per_round": first["bytes_per_round"],
            "circuits_per_client_step": first["circuits_per_client_step"],
            "metric_circuits_unavailable": first["metric_circuits_unavailable"],
            "median_bytes_to_target": float(np.median(reached))
            * first["bytes_per_round"]
            if reached
            else None,
            "wall_clock_mean_s": float(np.mean(timed)) if timed else None,
            "wall_clock_runs": len(timed),
            "wall_clock_excluded_runs": len(seeds) - len(timed),
        }
    return rows


def fqngd_vs_baselines(records: dict) -> dict:
    """Frozen per-baseline rules for C1-C3 within one quantum system."""
    out = {}
    for baseline in ("sgd", "adagrad", "adam"):
        fq = [records["fqngd"][s] for s in SEEDS]
        base = [records[baseline][s] for s in SEEDS]
        accuracy = _paired(
            [r["test_accuracy"] for r in fq], [r["test_accuracy"] for r in base]
        )
        accuracy["supported"] = (
            accuracy["mean_diff"] > ACCURACY_MARGIN_POINTS
            and accuracy["paired_t_p"] < ALPHA_BONFERRONI
        )
        both = [
            (f["steps_to_target"], b["steps_to_target"])
            for f, b in zip(fq, base, strict=True)
            if f["steps_to_target"] is not None and b["steps_to_target"] is not None
        ]
        if len(both) == len(SEEDS):
            steps = _paired([f for f, _ in both], [b for _, b in both])
            steps["supported"] = (
                steps["mean_diff"] < 0 and steps["paired_t_p"] < ALPHA_BONFERRONI
            )
            steps["evaluable"] = True
        else:
            # A seed that never reaches the target: only the counts are comparable.
            fq_reached = sum(r["steps_to_target"] is not None for r in fq)
            base_reached = sum(r["steps_to_target"] is not None for r in base)
            steps = {
                "evaluable": False,
                "fqngd_seeds_reaching_target": fq_reached,
                "baseline_seeds_reaching_target": base_reached,
                "supported": fq_reached == len(SEEDS) and base_reached == 0,
            }
        circuit_counts = [r["circuits_per_client_step"] for r in fq + base]
        if steps.get("evaluable") and None not in circuit_counts:
            communication = _paired(
                [r["steps_to_target"] * r["bytes_per_round"] for r in fq],
                [r["steps_to_target"] * r["bytes_per_round"] for r in base],
            )
            circuits = _paired(
                [r["steps_to_target"] * r["circuits_per_client_step"] for r in fq],
                [r["steps_to_target"] * r["circuits_per_client_step"] for r in base],
            )
            for block in (communication, circuits):
                block["supported"] = (
                    block["mean_diff"] < 0 and block["paired_t_p"] < ALPHA_BONFERRONI
                )
            c3 = {"bytes_to_target": communication, "circuits_to_target": circuits}
        else:
            c3 = {
                "evaluable": False,
                "reason": "a seed misses the cost target or the metric-circuit count is unavailable",
            }
        out[baseline] = {"C2_accuracy": accuracy, "C1_steps_to_target": steps, "C3": c3}
    return out


def claim_outcome(per_baseline: dict, key: str, sub: str | None = None) -> str:
    """Frozen claim rule: all / some / none of the three baselines."""
    flags = []
    for result in per_baseline.values():
        block = result[key] if sub is None else result[key].get(sub)
        if (
            block is None
            or block.get("evaluable") is False
            and "supported" not in block
        ):
            return "UNRESOLVED"
        flags.append(bool(block["supported"]))
    if all(flags):
        return "SUPPORTED"
    return "PARTIALLY_SUPPORTED" if any(flags) else "UNSUPPORTED"


def quantum_vs_classical(all_records: dict) -> dict:
    """Frozen quantum-advantage rule against the validation-selected classical model."""
    reference = all_records[CLASSICAL_REFERENCE[0]][CLASSICAL_REFERENCE[1]]
    ref_acc = [reference[s]["test_accuracy"] for s in SEEDS]
    out = {}
    for system in ("gate_federated", "gate_centralized", "merlin_federated"):
        for optimizer, by_seed in all_records[system].items():
            result = _paired([by_seed[s]["test_accuracy"] for s in SEEDS], ref_acc)
            result["quantum_ahead"] = (
                result["mean_diff"] > ACCURACY_MARGIN_POINTS
                and result["paired_t_p"] < ALPHA_BONFERRONI
            )
            out[f"{system}/{optimizer}"] = result
    return out


def federation_identity(all_records: dict) -> dict:
    """Centralized minus federated test accuracy per optimizer (gate model)."""
    out = {}
    for optimizer in ("fqngd", "sgd", "adagrad", "adam"):
        central = [
            all_records["gate_centralized"][optimizer][s]["test_accuracy"]
            for s in SEEDS
        ]
        federated = [
            all_records["gate_federated"][optimizer][s]["test_accuracy"] for s in SEEDS
        ]
        result = _paired(central, federated)
        result["max_abs_diff_points"] = float(
            np.max(np.abs(np.array(central) - np.array(federated)))
        )
        out[optimizer] = result
    return out


def write_table(summary: dict, path: Path) -> None:
    """Flat CSV with one row per system and optimizer, plus paper-reported rows."""
    fields = [
        "system", "role", "provenance", "scope", "optimizer", "lr",
        "successful_runs", "expected_runs", "test_accuracy_mean", "test_accuracy_std",
        "train_accuracy_mean", "target_reached_seeds", "median_steps_to_target",
        "parameters", "bytes_per_round", "circuits_per_client_step",
        "median_bytes_to_target", "wall_clock_mean_s", "wall_clock_runs",
        "wall_clock_excluded_runs",
    ]  # fmt: skip
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for system, info in SYSTEMS.items():
            for optimizer in info["optimizers"]:
                row = summary["systems"][system][optimizer]
                writer.writerow(
                    {
                        "system": system,
                        "role": info["role"],
                        "provenance": info["provenance"],
                        "scope": info["scope"],
                        "optimizer": optimizer,
                        **{k: row[k] for k in fields if k in row},
                    }
                )
        for optimizer, value in PAPER_E1.items():
            writer.writerow(
                {
                    "system": "paper_reported",
                    "role": "paper Table 1 (gate VQC)",
                    "provenance": "paper-reported, single number, untuned",
                    "scope": "not commensurable in absolute terms",
                    "optimizer": optimizer,
                    "test_accuracy_mean": value,
                }
            )


def plot(summary: dict, path: Path) -> None:
    """Accuracy and convergence panels; paper values drawn as hollow markers."""
    order = ["sgd", "adagrad", "adam", "fqngd"]
    colors = {
        "gate_federated": "#4C72B0",
        "gate_centralized": "#8DA0CB",
        "merlin_federated": "#C44E52",
        "classical_mlp": "#55A868",
    }
    fig, (ax_acc, ax_steps) = plt.subplots(1, 2, figsize=(13, 4.8))
    width = 0.2
    for index, (system, info) in enumerate(SYSTEMS.items()):
        xs, means, stds, steps = [], [], [], []
        for position, optimizer in enumerate(order):
            row = summary["systems"][system].get(optimizer)
            if row is None:
                continue
            xs.append(position + (index - 1.5) * width)
            means.append(row["test_accuracy_mean"])
            stds.append(row["test_accuracy_std"])
            steps.append(row["median_steps_to_target"] or 0)
        label = f"{system} ({info['scope']})"
        ax_acc.bar(xs, means, width, yerr=stds, color=colors[system], label=label)
        ax_steps.bar(xs, steps, width, color=colors[system], label=system)
        for x, value in zip(xs, steps, strict=True):
            if value == 0:
                ax_steps.text(
                    x, 1, "never", rotation=90, ha="center", va="bottom", fontsize=7
                )
    ax_acc.scatter(
        range(len(order)),
        [PAPER_E1[o] for o in order],
        marker="D",
        facecolors="none",
        edgecolors="black",
        zorder=3,
        label="paper-reported (gate, untuned, 1 run)",
    )
    lowest = min(
        row["test_accuracy_mean"] - row["test_accuracy_std"]
        for system in summary["systems"].values()
        for row in system.values()
    )
    ax_acc.set_ylim(np.floor(lowest - 1.0), 101.5)
    ax_acc.set_xticks(range(len(order)), order)
    ax_acc.set_ylabel("test accuracy (%), mean ± std over 5 paired seeds")
    ax_acc.set_title("E1 binary {2,5}: test accuracy (classical: no FQNGD)")
    ax_acc.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)
    ax_steps.set_xticks(range(len(order)), order)
    ax_steps.set_ylabel(f"median updates to training cost {COST_TARGET}")
    ax_steps.set_title("Convergence: updates (communication rounds) to target")
    ax_steps.legend(fontsize=7)
    fig.text(
        0.5,
        0.005,
        "Matching: same PCA-8 features, splits, 6 IID clients (centralized: 1), 200 updates, "
        "equal-budget lr tuning on validation. Parameters: gate 96, MerLin 112, MLP 101. "
        "MerLin = simulated photonic adaptation. Preliminary (n=5).",
        ha="center",
        fontsize=7,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    all_records = {name: load_system(info["sweep"]) for name, info in SYSTEMS.items()}
    for name, info in SYSTEMS.items():
        for optimizer in info["optimizers"]:
            if sorted(all_records[name].get(optimizer, {})) != SEEDS:
                raise RuntimeError(f"{name}/{optimizer} does not have seeds {SEEDS}")
    summary = {
        "scope": "E1 binary {2,5}; preliminary (5 paired seeds); MerLin is a simulated adaptation",
        "rules": {
            "accuracy_margin_points": ACCURACY_MARGIN_POINTS,
            "alpha_bonferroni": ALPHA_BONFERRONI,
            "cost_target": float(COST_TARGET),
            "classical_reference": "/".join(CLASSICAL_REFERENCE),
        },
        "systems": {
            name: summarize_system(records) for name, records in all_records.items()
        },
        "fqngd_vs_baselines": {},
        "claims": {},
    }
    for system in ("gate_federated", "gate_centralized", "merlin_federated"):
        per_baseline = fqngd_vs_baselines(all_records[system])
        summary["fqngd_vs_baselines"][system] = per_baseline
        summary["claims"][system] = {
            "C1_convergence": claim_outcome(per_baseline, "C1_steps_to_target"),
            "C2_accuracy": claim_outcome(per_baseline, "C2_accuracy"),
            "C3_bytes_to_target": claim_outcome(per_baseline, "C3", "bytes_to_target"),
            "C3_circuits_to_target": claim_outcome(
                per_baseline, "C3", "circuits_to_target"
            ),
        }
    summary["quantum_vs_classical"] = quantum_vs_classical(all_records)
    summary["federation_identity_gate"] = federation_identity(all_records)
    results = PROJECT_DIR / "results"
    (results / "comparison_e1.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_table(summary, results / "comparison_e1.csv")
    plot(summary, results / "fair_comparison_e1.png")
    print(json.dumps({"claims": summary["claims"]}, indent=2))


if __name__ == "__main__":
    main()
