"""Phase 05 fair-comparison table, generated from structured run artifacts.

Usage (from the paper folder)::

    .venv/bin/python utils/fair_comparison.py \
        --e1 outdir/<run> --e2 outdir/<run> --e6 outdir/<run> --e6-equal-noise outdir/<run> \
        --e7 outdir/<run> --e8 outdir/<run> --e10 outdir/<run> \
        --merlin-e1 outdir/<run> --merlin-e2 outdir/<run> --timing outdir/<run>

Applies the frozen protocol of ``LOG.md`` → "Phase 5 Comparison Plan": full-precision
means, 95% CI half-widths from ``metrics.json``, and the tie rule
``|Δ| <= max(CI95_a, CI95_b)`` (classification errors also ``|Δ| <= 0.05``).
Writes ``results/fair_comparison.md``, ``.json`` and ``.png``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.plotting import PAPER_TARGETS, load_metrics  # noqa: E402

CLASSIFICATION_TIE = 0.05
CASES = ("z2z2", "trs", "none")


def _stat(entry: dict) -> dict:
    """Mean / CI / n from a ``_summary`` dict; rejects non-finite values."""
    mean, ci, n = entry["mean"], entry.get("ci95_halfwidth") or 0.0, entry["n"]
    if not (math.isfinite(mean) and math.isfinite(ci)):
        raise ValueError(f"non-finite metric {entry}")
    return {"mean": float(mean), "ci95": float(ci), "n": int(n)}


def _expected(run: Path) -> int:
    snapshot = json.loads((run / "config_snapshot.json").read_text())
    return len(snapshot["seeds"])


def _completed(run: Path) -> None:
    status = json.loads((run / "run_status.json").read_text())
    if status["status"] != "COMPLETED":
        raise RuntimeError(f"{run} is {status['status']}, not COMPLETED")


def decide(a: dict, b: dict, direction: str, classification: bool) -> str:
    """Frozen tie rule. Returns 'tie', 'A better' or 'B better'."""
    delta = a["mean"] - b["mean"]
    tolerance = max(a["ci95"], b["ci95"])
    if classification:
        tolerance = max(tolerance, CLASSIFICATION_TIE)
    if abs(delta) <= tolerance:
        return "tie within variability"
    a_better = delta < 0 if direction == "minimize" else delta > 0
    return "method better" if a_better else "baseline better"


def regression_systems(e1: dict, merlin_e1: dict | None) -> dict:
    curve = e1["aggregate"]["learning_curve_test_rmse"]
    systems = {
        "KRR Gaussian, mitigated labels (paper method)": _stat(
            curve["mitigated"]["gaussian"]["200"]
        ),
        "KRR NTK(2), mitigated labels (paper method)": _stat(
            curve["mitigated"]["ntk_depth2"]["200"]
        ),
        "KRR Dirichlet, mitigated labels (paper)": _stat(
            curve["mitigated"]["dirichlet"]["200"]
        ),
        "KRR Gaussian, raw labels (control)": _stat(curve["raw"]["gaussian"]["200"]),
        "KRR Gaussian, exact labels (ceiling)": _stat(
            curve["exact"]["gaussian"]["200"]
        ),
        "Mean predictor (floor)": _stat(e1["aggregate"]["mean_predictor_test_rmse"]),
        "Training data itself, mitigated (paper red line)": _stat(
            e1["aggregate"]["training_data_rmse_mitigated"]
        ),
    }
    if merlin_e1 is not None:
        mcurve = merlin_e1["aggregate"]["learning_curve_test_rmse"]
        systems["MerLin data: KRR Gaussian, mitigated (adaptation)"] = _stat(
            mcurve["mitigated"]["gaussian"]["200"]
        )
        systems["MerLin data: KRR NTK(2), mitigated (adaptation)"] = _stat(
            mcurve["mitigated"]["ntk_depth2"]["200"]
        )
    return systems


def ssh_stat(metrics: dict, kernel: str) -> dict:
    values = [
        np.mean(s["ssh_transfer"]["mitigated"][kernel]["rmse"])
        for s in metrics["per_seed"]
    ]
    n = len(values)
    std = float(np.std(values, ddof=1))
    return {"mean": float(np.mean(values)), "ci95": 1.96 * std / math.sqrt(n), "n": n}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in (
        "e1",
        "e2",
        "e6",
        "e6-equal-noise",
        "e7",
        "e8",
        "e10",
        "merlin-e1",
        "merlin-e2",
        "timing",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument(
        "--results", type=Path, default=Path(__file__).resolve().parents[1] / "results"
    )
    args = parser.parse_args()
    runs = {k: v for k, v in vars(args).items() if k != "results"}
    for run in runs.values():
        _completed(run)
    metrics = {key: load_metrics(path) for key, path in runs.items()}
    timing = metrics["timing"]

    comparisons, systems_rows = [], []

    # --- regression (C1/C2, C9, MerLin)
    reg = regression_systems(metrics["e1"], metrics["merlin_e1"])
    reg_time = timing["regression_seconds"]
    time_key = {
        "Gaussian": "gaussian",
        "NTK(2)": "ntk_depth2",
        "Dirichlet": "dirichlet",
    }
    for name, stat in reg.items():
        seconds = next(
            (reg_time[v] for k, v in time_key.items() if k in name and "KRR" in name),
            None,
        )
        systems_rows.append(
            {
                "system": name,
                "task": "E1 test RMSE vs ED, N=200 (minimize)",
                "provenance": "local (MerLin adaptation)"
                if "MerLin" in name
                else "local",
                "scope": "substitute-data V4",
                "runs": f"{stat['n']}/{_expected(runs['merlin_e1'] if 'MerLin' in name else runs['e1'])}",
                **stat,
                "matching": "same x, N, λ protocol, splits; label source differs",
                "seconds": seconds,
            }
        )
    g, ntk = (
        reg["KRR Gaussian, mitigated labels (paper method)"],
        reg["KRR NTK(2), mitigated labels (paper method)"],
    )
    pairs = [
        (
            "C1/C2",
            "KRR Gaussian mitigated",
            g,
            "mean predictor (floor)",
            reg["Mean predictor (floor)"],
            "minimize",
        ),
        (
            "C1/C2",
            "KRR Gaussian mitigated",
            g,
            "KRR Gaussian raw labels",
            reg["KRR Gaussian, raw labels (control)"],
            "minimize",
        ),
        (
            "C1/C2",
            "KRR Gaussian mitigated",
            g,
            "KRR Gaussian exact labels (ceiling)",
            reg["KRR Gaussian, exact labels (ceiling)"],
            "minimize",
        ),
        (
            "C9",
            "KRR Gaussian",
            g,
            "KRR Dirichlet",
            reg["KRR Dirichlet, mitigated labels (paper)"],
            "minimize",
        ),
        (
            "C9",
            "KRR NTK(2)",
            ntk,
            "KRR Dirichlet",
            reg["KRR Dirichlet, mitigated labels (paper)"],
            "minimize",
        ),
        (
            "MerLin",
            "MerLin-data KRR Gaussian",
            reg["MerLin data: KRR Gaussian, mitigated (adaptation)"],
            "qubit-model KRR Gaussian",
            g,
            "minimize",
        ),
        (
            "MerLin",
            "MerLin-data KRR NTK(2)",
            reg["MerLin data: KRR NTK(2), mitigated (adaptation)"],
            "qubit-model KRR NTK(2)",
            ntk,
            "minimize",
        ),
    ]
    for kernel in ("gaussian", "ntk_depth2"):
        pairs.append(
            (
                "C3",
                f"SSH {kernel} mitigated",
                ssh_stat(metrics["e2"], kernel),
                "SSH Dirichlet",
                ssh_stat(metrics["e2"], "dirichlet"),
                "minimize",
            )
        )
        pairs.append(
            (
                "MerLin",
                f"MerLin-data SSH {kernel}",
                ssh_stat(metrics["merlin_e2"], kernel),
                f"qubit-model SSH {kernel}",
                ssh_stat(metrics["e2"], kernel),
                "minimize",
            )
        )

    # --- SPT classification (C4)
    class_time = timing["classification_seconds"]
    for label, key in (("primary", "e6"), ("equal-noise ablation", "e6_equal_noise")):
        agg = metrics[key]["aggregate_error"]
        for case in CASES:
            for system in (
                "shadow_normalized_inductive",
                "pauli_linear",
                "pauli_rbf",
                "sop_threshold",
            ):
                stat = _stat(agg[case][system])
                timed = {
                    "shadow_normalized_inductive": "shadow_kernel_pca_svm",
                    "pauli_linear": "pauli_linear_svm",
                    "pauli_rbf": "pauli_rbf_svm",
                    "sop_threshold": "sop_threshold",
                }[system]
                systems_rows.append(
                    {
                        "system": f"{system} [{case}, {label}]",
                        "task": "E6 SPT test error (minimize)",
                        "provenance": "local",
                        "scope": "substitute-data V4",
                        "runs": f"{stat['n']}/{_expected(runs[key])}",
                        **stat,
                        "matching": "same shadows (T=100), splits, C grid by LOO",
                        "seconds": class_time[case][timed]["mean"]
                        if label == "primary"
                        else None,
                    }
                )
            shadow = _stat(agg[case]["shadow_normalized_inductive"])
            for baseline in ("sop_threshold", "pauli_linear", "pauli_rbf"):
                pairs.append(
                    (
                        f"C4 ({label})",
                        f"shadow kernel [{case}]",
                        shadow,
                        f"{baseline} [{case}]",
                        _stat(agg[case][baseline]),
                        "minimize",
                    )
                )
    # --- cluster-Ising (C5)
    e7 = metrics["e7"]["aggregate"]
    pairs.append(
        (
            "C5",
            "shadow classifier",
            _stat(e7["shadow_success"]),
            "Pauli linear SVM",
            _stat(e7["pauli_linear_success"]),
            "maximize",
        )
    )
    # --- topological (C6): topological vs control AUC by depth
    e8 = metrics["e8"]["aggregate"]
    for depth in sorted(e8["topological"]["shadow_normalized_inductive"], key=int):
        pairs.append(
            (
                "C6",
                f"surface code AUC d_LU={depth}",
                _stat(e8["topological"]["shadow_normalized_inductive"][depth]["auc"]),
                f"control AUC d_LU={depth}",
                _stat(e8["control"]["shadow_normalized_inductive"][depth]["auc"]),
                "maximize",
            )
        )
    # --- Renyi (C12/C13)
    e10 = metrics["e10"]["aggregate_error"]
    pairs.append(
        (
            "C12",
            "ML linear SVM (MEM)",
            _stat(e10["ml_mem"]),
            "Rényi-2 TEE (paper weights)",
            _stat(e10["tee_paper_weights"]),
            "minimize",
        )
    )
    pairs.append(
        (
            "C12",
            "paper's printed ML weights",
            _stat(e10["ml_paper_weights"]),
            "Rényi-2 TEE (paper weights)",
            _stat(e10["tee_paper_weights"]),
            "minimize",
        )
    )
    pairs.append(
        (
            "C13",
            "ML on MEM data",
            _stat(e10["ml_mem"]),
            "ML on raw data",
            _stat(e10["ml_raw"]),
            "minimize",
        )
    )

    for claim, a_name, a, b_name, b, direction in pairs:
        classification = claim.startswith(("C4", "C5", "C12", "C13"))
        comparisons.append(
            {
                "claim": claim,
                "method": a_name,
                "method_mean": a["mean"],
                "method_ci95": a["ci95"],
                "baseline": b_name,
                "baseline_mean": b["mean"],
                "baseline_ci95": b["ci95"],
                "n": [a["n"], b["n"]],
                "direction": direction,
                "decision": decide(a, b, direction, classification),
                "status": "COMMENSURABLE"
                if not claim.startswith("C6")
                else "PARTIALLY_COMMENSURABLE (control construction [U])",
            }
        )

    lines = [
        "## Pairwise comparisons (frozen tie rule)",
        "",
        "| Claim | Method | Baseline | Method mean ± CI95 | Baseline mean ± CI95 | n | Direction | Decision | Status |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for c in comparisons:
        lines.append(
            f"| {c['claim']} | {c['method']} | {c['baseline']} | {c['method_mean']:.4f} ± {c['method_ci95']:.4f} | "
            f"{c['baseline_mean']:.4f} ± {c['baseline_ci95']:.4f} | {c['n'][0]}/{c['n'][1]} | {c['direction']} | {c['decision']} | {c['status']} |"
        )
    lines += [
        "",
        "## Systems (locally executed; paper values in the last section)",
        "",
        "| System | Task | Provenance | Scope | Successful/expected | Mean | CI95 | Matching basis | Median wall-clock per fit (s) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in systems_rows:
        seconds = "—" if r["seconds"] is None else f"{r['seconds']:.3f}"
        lines.append(
            f"| {r['system']} | {r['task']} | {r['provenance']} | {r['scope']} | {r['runs']} | {r['mean']:.4f} | {r['ci95']:.4f} | {r['matching']} | {seconds} |"
        )
    lines += [
        "",
        "## Data generation cost per data point (s)",
        "",
        *[
            f"- {k}: {v:.3f}"
            for k, v in timing["data_generation_seconds_per_point"].items()
        ],
        f"- hardware: {timing['hardware']}",
        "",
        "## Paper-reported values (not locally executed)",
        "",
        *[
            f"- {exp} {label}: {value} ({kind}, {source})"
            for kind, exp, label, value, source in PAPER_TARGETS
        ],
    ]
    text = "\n".join(lines)
    print(text)
    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / "fair_comparison.md").write_text(text + "\n")
    (args.results / "fair_comparison.json").write_text(
        json.dumps(
            {
                "runs": {k: str(v) for k, v in runs.items()},
                "tie_rule": {
                    "ci": "max CI95",
                    "classification_absolute": CLASSIFICATION_TIE,
                },
                "comparisons": comparisons,
                "systems": systems_rows,
                "timing": timing,
            },
            indent=2,
            default=str,
        )
    )
    _plot(metrics, class_time, args.results / "fair_comparison.png")


def _plot(metrics: dict, class_time: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from lib.plotting import MARKERS, SERIES

    systems = [
        ("shadow_normalized_inductive", "Shadow kernel (paper)"),
        ("pauli_rbf", "Local-Pauli RBF SVM (fair baseline)"),
        ("pauli_linear", "Local-Pauli linear SVM (fair baseline)"),
        ("sop_threshold", "SOP threshold (paper baseline)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, (key, title) in zip(
        axes,
        (
            ("e6", "Primary noise (phase-dependent)"),
            ("e6_equal_noise", "Ablation: equal noise"),
        ),
        strict=True,
    ):
        agg = metrics[key]["aggregate_error"]
        x = np.arange(len(CASES))
        for index, (system, label) in enumerate(systems):
            means = [agg[c][system]["mean"] for c in CASES]
            cis = [agg[c][system]["ci95_halfwidth"] or 0.0 for c in CASES]
            ax.errorbar(
                x + (index - 1.5) * 0.12,
                means,
                yerr=cis,
                fmt=MARKERS[index],
                color=SERIES[index],
                ms=7,
                capsize=3,
                lw=1.5,
                label=label,
            )
        ax.axhline(0.5, color="#888888", lw=0.8, ls="--")
        ax.set_xticks(x, ["ℤ2⊗ℤ2", "TRS", "no symmetry"])
        ax.set_title(
            f"{title} (n = {agg['z2z2']['shadow_normalized_inductive']['n']} instances)"
        )
        ax.grid(alpha=0.3, lw=0.5, axis="y")
    axes[0].set_ylabel("Test classification error (mean ± 95% CI)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.95),
        ncol=2,
        frameon=False,
    )
    fig.suptitle(
        "E6 SPT classification: paper method vs matched baselines (same shadows, same splits)",
        y=1.02,
    )
    fig.text(
        0.01,
        -0.04,
        "Locally executed, substitute-data V4 (simulated noise model). Dashed line: chance.",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.8))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print("wrote", path)


if __name__ == "__main__":
    main()
