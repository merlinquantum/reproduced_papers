"""Compare the Phase 04 MerLin adaptation runs with the Phase 03 reproduction runs.

Usage (from the paper folder)::

    .venv/bin/python utils/compare_merlin.py \
        --e1 outdir/<phase03_e1> outdir/<merlin_e1> [outdir/<merlin_e1_shot_noise>] \
        --e2 outdir/<phase03_e2> outdir/<merlin_e2> \
        --e3 outdir/<phase03_e3> outdir/<merlin_e3>

Reads ``metrics.json`` at full precision, evaluates the preservation criteria
declared in the Phase 4 Adaptation Plan (LOG.md), prints a markdown table, and
writes ``results/merlin_comparison.json`` plus ``results/merlin_comparison.png``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.plotting import load_metrics  # noqa: E402

KERNELS = ("gaussian", "ntk_depth2", "dirichlet")
RATIO_TOLERANCE = 1.5
EDGE_TOLERANCE = 0.05


def _label(metrics: dict, run_dir: Path) -> str:
    return f"{metrics.get('variant', run_dir.name)} ({run_dir.name})"


def learning_curve(metrics: dict, kernel: str, source: str = "mitigated") -> dict:
    curve = metrics["aggregate"]["learning_curve_test_rmse"][source][kernel]
    return {int(n): curve[n] for n in curve}


def ssh_summary(metrics: dict, kernel: str) -> dict:
    rmse = [
        np.mean(s["ssh_transfer"]["mitigated"][kernel]["rmse"])
        for s in metrics["per_seed"]
    ]
    edge_error = [
        abs(
            s["ssh_transfer"]["mitigated"][kernel]["edge_predicted"][-1]
            - s["ssh_transfer"]["edge_exact"][-1]
        )
        for s in metrics["per_seed"]
    ]
    return {
        "ssh_rmse_mean": float(np.mean(rmse)),
        "edge_error_w175": float(np.mean(edge_error)),
    }


def lambda_curve(metrics: dict, kernel: str = "gaussian") -> dict:
    sweeps = [s["lambda_sweep"][kernel] for s in metrics["per_seed"]]
    lambdas = sorted(sweeps[0], key=float)
    return {
        lam: float(np.mean([s[lam]["test_rmse"] for s in sweeps])) for lam in lambdas
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--e1", nargs="+", type=Path, required=True)
    parser.add_argument("--e2", nargs=2, type=Path, required=True)
    parser.add_argument("--e3", nargs=2, type=Path, required=True)
    parser.add_argument(
        "--results", type=Path, default=Path(__file__).resolve().parents[1] / "results"
    )
    args = parser.parse_args()

    e1 = [(path, load_metrics(path)) for path in args.e1]
    rows, criteria = [], {}
    for path, metrics in e1:
        n_max = max(learning_curve(metrics, "gaussian"))
        row = {"run": _label(metrics, path), "n_max": n_max}
        for kernel in KERNELS:
            curve = learning_curve(metrics, kernel)
            row[kernel] = curve[n_max]["mean"]
            row[f"{kernel}_ci95"] = curve[n_max]["ci95_halfwidth"]
            row[f"{kernel}_n20"] = curve[min(curve)]["mean"]
        row["train_raw"] = metrics["aggregate"]["training_data_rmse_raw"]["mean"]
        row["train_mitigated"] = metrics["aggregate"]["training_data_rmse_mitigated"][
            "mean"
        ]
        rows.append(row)
    ref_row, ada_row = rows[0], rows[1]
    criteria["e1_ratio_gaussian"] = ada_row["gaussian"] / ref_row["gaussian"]
    criteria["e1_ratio_ntk"] = ada_row["ntk_depth2"] / ref_row["ntk_depth2"]
    criteria["e1_within_tolerance"] = bool(
        max(criteria["e1_ratio_gaussian"], criteria["e1_ratio_ntk"]) <= RATIO_TOLERANCE
    )
    criteria["e1_kernel_ranking"] = bool(
        max(ada_row["gaussian"], ada_row["ntk_depth2"]) < ada_row["dirichlet"]
    )
    criteria["e1_decreasing"] = bool(
        all(ada_row[f"{k}_n20"] > ada_row[k] for k in KERNELS)
    )

    e2_ref, e2_ada = (load_metrics(p) for p in args.e2)
    ssh = {
        kernel: {
            "phase03": ssh_summary(e2_ref, kernel),
            "merlin": ssh_summary(e2_ada, kernel),
        }
        for kernel in KERNELS
    }
    criteria["e2_ratio_gaussian"] = (
        ssh["gaussian"]["merlin"]["ssh_rmse_mean"]
        / ssh["gaussian"]["phase03"]["ssh_rmse_mean"]
    )
    criteria["e2_ratio_ntk"] = (
        ssh["ntk_depth2"]["merlin"]["ssh_rmse_mean"]
        / ssh["ntk_depth2"]["phase03"]["ssh_rmse_mean"]
    )
    criteria["e2_edge_error_max"] = max(
        ssh[k]["merlin"]["edge_error_w175"] for k in ("gaussian", "ntk_depth2")
    )
    criteria["e2_preserved"] = bool(
        max(criteria["e2_ratio_gaussian"], criteria["e2_ratio_ntk"]) <= RATIO_TOLERANCE
        and criteria["e2_edge_error_max"] <= EDGE_TOLERANCE
    )
    e3_ref, e3_ada = (load_metrics(p) for p in args.e3)
    lambdas = {"phase03": lambda_curve(e3_ref), "merlin": lambda_curve(e3_ada)}
    criteria["preserves_original_behaviour"] = bool(
        criteria["e1_within_tolerance"]
        and criteria["e1_kernel_ranking"]
        and criteria["e1_decreasing"]
        and criteria["e2_preserved"]
    )

    print("| Run | N | Gaussian | NTK(2) | Dirichlet | train raw | train mitigated |")
    print("|---|---|---|---|---|---|---|")
    for row in rows:
        print(
            f"| {row['run']} | {row['n_max']} | {row['gaussian']:.4f}±{row['gaussian_ci95']:.4f} | "
            f"{row['ntk_depth2']:.4f}±{row['ntk_depth2_ci95']:.4f} | {row['dirichlet']:.4f}±{row['dirichlet_ci95']:.4f} | "
            f"{row['train_raw']:.4f} | {row['train_mitigated']:.4f} |"
        )
    print(
        "\nSSH (mitigated labels): kernel | Phase 03 RMSE mean / edge err | MerLin RMSE mean / edge err"
    )
    for kernel, values in ssh.items():
        print(
            f"  {kernel}: {values['phase03']['ssh_rmse_mean']:.4f} / {values['phase03']['edge_error_w175']:.3f}"
            f" | {values['merlin']['ssh_rmse_mean']:.4f} / {values['merlin']['edge_error_w175']:.3f}"
        )
    print("\nE3 Gaussian test RMSE by lambda (Phase 03 | MerLin):")
    for lam in lambdas["phase03"]:
        print(f"  {lam}: {lambdas['phase03'][lam]:.4f} | {lambdas['merlin'][lam]:.4f}")
    print("\nCriteria:", json.dumps(criteria, indent=1))

    args.results.mkdir(parents=True, exist_ok=True)
    out = {
        "runs": {
            "e1": [str(p) for p in args.e1],
            "e2": [str(p) for p in args.e2],
            "e3": [str(p) for p in args.e3],
        },
        "e1_rows": rows,
        "ssh": ssh,
        "lambda_curve_gaussian": lambdas,
        "criteria": criteria,
        "tolerances": {"ratio": RATIO_TOLERANCE, "edge": EDGE_TOLERANCE},
    }
    (args.results / "merlin_comparison.json").write_text(json.dumps(out, indent=2))
    _plot(e1, args.results / "merlin_comparison.png")


def _plot(e1_runs: list, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from lib.plotting import MARKERS, SERIES

    names = {
        0: "Phase 03 (qubit noise model)",
        1: "MerLin, calibrated σ",
        2: "MerLin, σ = 0 (shot noise)",
    }
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, kernel in zip(axes, KERNELS, strict=True):
        for index, (_, metrics) in enumerate(e1_runs):
            curve = learning_curve(metrics, kernel)
            ns = sorted(curve)
            ax.errorbar(
                ns,
                [curve[n]["mean"] for n in ns],
                yerr=[curve[n]["ci95_halfwidth"] for n in ns],
                color=SERIES[index],
                marker=MARKERS[index],
                ms=5,
                lw=2,
                capsize=2,
                label=names.get(index, f"run {index}"),
            )
        ax.set_title(
            {
                "gaussian": "Gaussian",
                "ntk_depth2": "NTK (depth 2)",
                "dirichlet": "Dirichlet",
            }[kernel]
        )
        ax.set_xlabel("N training points")
        ax.set_yscale("log")
        ax.grid(alpha=0.3, lw=0.5)
    axes[0].set_ylabel("Test RMSE vs ED (mitigated labels)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=3,
        frameon=False,
    )
    fig.suptitle(
        "E1 learning curves: qubit noise model vs MerLin photonic data", y=1.06
    )
    fig.text(
        0.01,
        -0.04,
        "MerLin adaptation (Phase 04), simulated 6-photon / 12-mode chip, FOCK/PNR; substitute-data V4. "
        "Mean ± 95% CI over 5 seeds.",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print("wrote", path)


if __name__ == "__main__":
    main()
