"""Plot the Phase 3 figures from completed sweep directories.

Reads ``sweep_status.json`` and per-run ``metrics.json`` of the sweeps passed
on the command line; no run directory is hard-coded. Every figure is written to
``--out-dir`` (a sweep directory or any folder) and to ``results/``.

Usage::

    python utils/plot_sweeps.py --main <sweep_dir> --label "lr=0.01 (paper)" \\
        [--regularizer <dir>] [--power <dir>] [--tag lr0.01]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate_sweep import get_metric, load_completed_runs  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
SNRS = [11, 13, 15, 17, 19]
ALPHAS = ["0.1", "1", "10"]


def stats(runs: dict, candidate: str, metric: str) -> tuple[float, float]:
    values = [get_metric(m, metric) for (c, _), m in runs.items() if c == candidate]
    if not values:
        raise KeyError(f"No completed runs for candidate {candidate}")
    return float(np.mean(values)), float(np.std(values, ddof=1))


def save(fig, name: str, out_dirs: list[Path]) -> None:
    for out_dir in out_dirs:
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_snr(runs: dict, label: str, tag: str, out_dirs: list[Path]) -> None:
    """eSQFL accuracy per depth versus average SNR (paper Fig. 4)."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, alpha in zip(axes, ALPHAS):
        for depth, name in enumerate(("L1", "L2", "L3")):
            mean, std = zip(
                *[
                    stats(
                        runs, f"esqfl_snr{s}_a{alpha}", f"final_test.accuracy[{depth}]"
                    )
                    for s in SNRS
                ]
            )
            ax.errorbar(SNRS, mean, yerr=std, marker="o", capsize=3, label=name)
        ax.set_title(f"Dirichlet alpha = {alpha}")
        ax.set_xlabel("average SNR (dB)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("test accuracy (mean +- std, 5 seeds)")
    axes[0].legend()
    fig.suptitle(f"eSQFL accuracy vs SNR, {label} [preliminary, 5 seeds]")
    save(fig, f"fig_snr_vs_accuracy_{tag}.png", out_dirs)


def plot_baselines(runs: dict, label: str, tag: str, out_dirs: list[Path]) -> None:
    """eSQFL vs Vanilla QFL vs Vanilla SQNN per depth (paper Figs. 5-6)."""
    models = [
        ("esqfl_snr17", "eSQFL"),
        ("vanilla_sqnn_snr17", "Vanilla SQNN"),
        ("vanilla_qfl_snr17", "Vanilla QFL"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    width = 0.26
    for ax, alpha in zip(axes, ALPHAS):
        for k, (prefix, name) in enumerate(models):
            mean, std = zip(
                *[
                    stats(runs, f"{prefix}_a{alpha}", f"final_test.accuracy[{d}]")
                    for d in range(3)
                ]
            )
            ax.bar(
                np.arange(3) + (k - 1) * width,
                mean,
                width,
                yerr=std,
                capsize=3,
                label=name,
            )
        ax.set_xticks(range(3), ["L1", "L2", "L3"])
        ax.set_title(f"alpha = {alpha}, 17 dB")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("test accuracy (mean +- std)")
    axes[0].legend()
    fig.suptitle(f"Depth-wise accuracy of eSQFL and baselines, {label} [preliminary]")
    save(fig, f"fig_baselines_{tag}.png", out_dirs)


def plot_entropy_fidelity(
    runs: dict, label: str, tag: str, out_dirs: list[Path]
) -> None:
    """Entanglement entropy and fidelity to the full-depth state per depth, CU vs rotation+CNOT."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, metric, title in (
        (axes[0], "entanglement_entropy", "entanglement entropy"),
        (axes[1], "fidelity_to_full", "fidelity to full depth"),
    ):
        for k, (prefix, name) in enumerate(
            (("esqfl_snr17", "eSQFL (CU)"), ("vanilla_sqnn_snr17", "Vanilla SQNN"))
        ):
            mean, std = zip(
                *[
                    stats(runs, f"{prefix}_a10", f"final_test.{metric}[{d}]")
                    for d in range(3)
                ]
            )
            ax.bar(
                np.arange(3) + (k - 0.5) * 0.35,
                mean,
                0.35,
                yerr=std,
                capsize=3,
                label=name,
            )
        ax.set_xticks(range(3), ["L1", "L2", "L3"])
        ax.set_title(f"{title} (alpha 10)")
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend()
    fig.suptitle(f"State properties, {label} [preliminary]")
    save(fig, f"fig_entropy_fidelity_{tag}.png", out_dirs)


def plot_regularizer(runs: dict, label: str, out_dirs: list[Path]) -> None:
    """Lambda sweep (Fig. 8) and IPFD vs IPKD (Fig. 7)."""
    lambdas = ["0", "0.001", "0.01", "1"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, alpha in zip(axes, ("0.1", "10")):
        for depth, name in enumerate(("L1", "L2", "L3")):
            mean, std = zip(
                *[
                    stats(
                        runs,
                        f"ipfd_lambda{lam}_a{alpha}",
                        f"final_test.accuracy[{depth}]",
                    )
                    for lam in lambdas
                ]
            )
            ax.errorbar(
                range(4), mean, yerr=std, marker="o", capsize=3, label=f"IPFD {name}"
            )
            kd_mean, _ = stats(
                runs, f"ipkd_lambda0.01_a{alpha}", f"final_test.accuracy[{depth}]"
            )
            ax.scatter(
                [2],
                [kd_mean],
                marker="x",
                color="k",
                zorder=5,
                label="IPKD (lambda 0.01)" if depth == 0 else None,
            )
        ax.set_xticks(range(4), lambdas)
        ax.set_xlabel("lambda")
        ax.set_title(f"alpha = {alpha}")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("test accuracy")
    axes[0].legend(fontsize=7)
    fig.suptitle(f"Regulariser weight and IPFD vs IPKD, {label} [preliminary]")
    save(fig, "fig_regularizer.png", out_dirs)


def plot_power(runs: dict, label: str, out_dirs: list[Path]) -> None:
    """Power-allocation comparison (Table II) at L3."""
    names = [n for n in dict.fromkeys(c for c, _ in runs) if n.startswith("L3_")]
    mean, std = zip(*[stats(runs, n, "final_test.accuracy[-1]") for n in names])
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(range(len(names)), mean, yerr=std, capsize=3)
    ax.set_xticks(
        range(len(names)),
        [n.removeprefix("L3_nu_") for n in names],
        rotation=40,
        ha="right",
    )
    ax.set_ylabel("L3 test accuracy")
    ax.set_title(f"Power allocation, L=3, {label} [preliminary]")
    ax.grid(axis="y", alpha=0.3)
    save(fig, "fig_power_allocation.png", out_dirs)


def plot_fidelity_tradeoff(runs: dict, plan: dict, out_dirs: list[Path]) -> None:
    """Fidelity of L1 to the full-depth state vs full-depth accuracy, one point per candidate."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    markers = {"uniform2pi": "o", "normal0.1": "s", "identity": "^"}
    for candidate in (c["name"] for c in plan["candidates"]):
        fid, fid_std = stats(runs, candidate, "final_test.fidelity_to_full[0]")
        acc, acc_std = stats(runs, candidate, "final_test.accuracy[-1]")
        init_name = candidate.split("_")[0]
        color = "C0" if "lam0.01" in candidate else "C3"
        ax.errorbar(
            fid,
            acc,
            xerr=fid_std,
            yerr=acc_std,
            fmt=markers[init_name],
            color=color,
            capsize=2,
        )
        ax.annotate(
            candidate.split("_")[-1],
            (fid, acc),
            fontsize=7,
            xytext=(3, 3),
            textcoords="offset points",
        )
    ax.scatter(
        [0.955],
        [0.558],
        marker="*",
        s=200,
        color="k",
        label="paper (Fig. 7 fidelity, Table II L3 acc)",
    )
    for name, marker in markers.items():
        ax.scatter([], [], marker=marker, color="grey", label=f"init {name}")
    ax.scatter([], [], color="C0", label="lambda 0.01, teacher detached")
    ax.scatter([], [], color="C3", label="lambda 0.5, teacher gradient")
    ax.set_xlabel("fidelity of L1 state to L3 state (test)")
    ax.set_ylabel("L3 test accuracy")
    ax.set_title("Fidelity-accuracy trade-off, alpha 10, 17 dB [preliminary, 5 seeds]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    save(fig, "fig_fidelity_tradeoff.png", out_dirs)


def plot_encoder_readout_tradeoff(runs: dict, plan: dict, out_dirs: list[Path]) -> None:
    """Fidelity of L1 to L3 vs L3 accuracy for the encoder x readout x a x lr sweep."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    colors = {
        ("rows", "z"): "C0",
        ("rows", "proj"): "C1",
        ("quadrants", "z"): "C2",
        ("quadrants", "proj"): "C3",
    }
    markers = {"lr0.01": "o", "lr0.05": "s"}
    for candidate in (c["name"] for c in plan["candidates"]):
        mapping, readout, scale, lr = candidate.split("_")
        fid, fid_std = stats(runs, candidate, "final_test.fidelity_to_full[0]")
        acc, acc_std = stats(runs, candidate, "final_test.accuracy[-1]")
        ax.errorbar(
            fid,
            acc,
            xerr=fid_std,
            yerr=acc_std,
            fmt=markers[lr],
            color=colors[(mapping, readout)],
            capsize=2,
        )
        ax.annotate(
            scale, (fid, acc), fontsize=7, xytext=(3, 3), textcoords="offset points"
        )
    ax.scatter(
        [0.955],
        [0.558],
        marker="*",
        s=200,
        color="k",
        label="paper (Fig. 7 fidelity, Table II L3 acc)",
    )
    for (mapping, readout), color in colors.items():
        ax.scatter([], [], color=color, label=f"{mapping} encoder, {readout} readout")
    for lr, marker in markers.items():
        ax.scatter([], [], marker=marker, color="grey", label=lr.replace("lr", "lr "))
    ax.set_xlabel("fidelity of L1 state to L3 state (test)")
    ax.set_ylabel("L3 test accuracy")
    ax.set_title(
        "Encoder / readout / observable scale a (labels), init N(0,0.1^2), alpha 10, 17 dB"
        " [preliminary, 5 seeds]",
        fontsize=9,
    )
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    save(fig, "fig_encoder_readout_tradeoff.png", out_dirs)


def plot_merlin_vs_gate(
    merlin_runs: dict, gate_runs: dict, out_dirs: list[Path]
) -> None:
    """MerLin adaptation vs gate model (same candidate names and seeds), alpha 0.1/1/10."""
    alphas = ("0.1", "1", "10")
    schemes = (
        ("esqfl", "eSQFL"),
        ("vanilla_qfl", "Vanilla QFL"),
        ("vanilla_sqnn", "Vanilla SQNN"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    width = 0.13
    for panel, (ax, alpha) in enumerate(zip(axes[:2], ("0.1", "10"))):
        for offset, (prefix, label) in enumerate(schemes):
            candidate = f"{prefix}_snr17_a{alpha}"
            for shift, (runs, hatch, backend) in enumerate(
                ((gate_runs, "", "gate"), (merlin_runs, "//", "MerLin"))
            ):
                means, stds = zip(
                    *(
                        stats(runs, candidate, f"final_test.accuracy[{depth}]")
                        for depth in range(3)
                    )
                )
                positions = np.arange(3) + (offset * 2 + shift - 2.5) * width
                ax.bar(
                    positions,
                    means,
                    width,
                    yerr=stds,
                    color=f"C{offset}",
                    hatch=hatch,
                    edgecolor="k",
                    capsize=2,
                    label=f"{label} ({backend})" if panel == 0 else None,
                )
        ax.set_xticks(range(3), ["L1", "L2", "L3"])
        ax.set_ylabel("test accuracy")
        ax.set_title(f"Accuracy per depth, alpha {alpha}, 17 dB")
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=7, ncol=2)
    ax = axes[2]
    for shift, (runs, hatch, backend) in enumerate(
        ((gate_runs, "", "gate"), (merlin_runs, "//", "MerLin"))
    ):
        for depth in range(2):
            means, stds = zip(
                *(
                    stats(
                        runs,
                        f"esqfl_snr17_a{a}",
                        f"final_test.fidelity_to_full[{depth}]",
                    )
                    for a in alphas
                )
            )
            positions = np.arange(3) + (shift * 2 + depth - 1.5) * 0.18
            ax.bar(
                positions,
                means,
                0.18,
                yerr=stds,
                color=f"C{depth + 3}",
                hatch=hatch,
                edgecolor="k",
                capsize=2,
                label=f"L{depth + 1} ({backend})",
            )
    ax.axhline(0.955, color="k", ls="--", lw=1, label="paper L1 (Fig. 7)")
    ax.set_xticks(range(3), [f"alpha {a}" for a in alphas])
    ax.set_ylabel("eSQFL fidelity to full depth")
    ax.set_title("eSQFL fidelity to full-depth state")
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle(
        "MerLin photonic ADAPTATION (hatched) vs gate-model reproduction, near-identity init, lr 0.01 [preliminary, 5 seeds]"
    )
    save(fig, "fig_merlin_vs_gate.png", out_dirs)


def plot_merlin_tuning(runs: dict, analysis: dict, out_dirs: list[Path]) -> None:
    """Untuned reference vs validation-selected setting for each photonic model."""
    labels = {
        "esqfl": "eSQFL",
        "vanilla_qfl": "Vanilla QFL",
        "vanilla_sqnn": "Vanilla SQNN",
    }
    fig, (ax_acc, ax_fid) = plt.subplots(
        1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [2.2, 1]}
    )
    width = 0.13
    for offset, (scheme, label) in enumerate(labels.items()):
        reference = f"{scheme}_a2_lr0.01_encpi"
        selected = analysis["schemes"][scheme]["selected"]
        for shift, (candidate, hatch, kind) in enumerate(
            ((reference, "", "untuned"), (selected, "//", "tuned"))
        ):
            means, stds = zip(
                *(
                    stats(runs, candidate, f"final_test.accuracy[{depth}]")
                    for depth in range(3)
                )
            )
            positions = np.arange(3) + (offset * 2 + shift - 2.5) * width
            ax_acc.bar(
                positions,
                means,
                width,
                yerr=stds,
                color=f"C{offset}",
                hatch=hatch,
                edgecolor="k",
                capsize=2,
                label=f"{label} {kind}",
            )
    ax_acc.set_xticks(range(3), ["L1", "L2", "L3"])
    ax_acc.set_ylabel("test accuracy")
    ax_acc.set_title("Untuned (a2, lr 0.01, enc pi) vs validation-selected")
    ax_acc.legend(fontsize=7, ncol=3)
    ax_acc.grid(axis="y", alpha=0.3)
    selected = analysis["schemes"]["esqfl"]["selected"]
    for shift, (candidate, hatch, kind) in enumerate(
        (("esqfl_a2_lr0.01_encpi", "", "untuned"), (selected, "//", "tuned"))
    ):
        means, stds = zip(
            *(
                stats(runs, candidate, f"final_test.fidelity_to_full[{depth}]")
                for depth in range(2)
            )
        )
        ax_fid.bar(
            np.arange(2) + (shift - 0.5) * 0.35,
            means,
            0.35,
            yerr=stds,
            color="C0",
            hatch=hatch,
            edgecolor="k",
            capsize=2,
            label=f"eSQFL {kind}",
        )
    ax_fid.axhline(0.955, color="k", ls="--", lw=1, label="paper L1 (Fig. 7)")
    ax_fid.set_xticks(range(2), ["L1", "L2"])
    ax_fid.set_ylabel("fidelity to full-depth state")
    ax_fid.set_title("eSQFL fidelity")
    ax_fid.legend(fontsize=7)
    ax_fid.grid(axis="y", alpha=0.3)
    fig.suptitle("MerLin ADAPTATION tuning, alpha 10, 17 dB [preliminary, 5 seeds]")
    save(fig, "fig_merlin_tuning.png", out_dirs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--main", type=Path, help="main_comparison sweep dir")
    parser.add_argument("--regularizer", type=Path)
    parser.add_argument("--power", type=Path)
    parser.add_argument(
        "--fidelity", type=Path, help="fidelity_init_lr_lambda sweep dir"
    )
    parser.add_argument(
        "--encoder-readout", type=Path, help="encoder_readout_scale sweep dir"
    )
    parser.add_argument("--merlin", type=Path, help="merlin_main_comparison sweep dir")
    parser.add_argument(
        "--gate-reference",
        type=Path,
        help="gate-model sweep with the same candidate names (main_comparison_init_normal0.1)",
    )
    parser.add_argument("--merlin-tuning", type=Path, help="merlin_tuning sweep dir")
    parser.add_argument(
        "--tuning-analysis",
        type=Path,
        help="JSON written by utils/analyze_merlin_tuning.py for that sweep",
    )
    parser.add_argument("--label", default="")
    parser.add_argument("--tag", default="paper_lr")
    args = parser.parse_args()
    if args.main:
        _, runs = load_completed_runs(args.main)
        out = [args.main / "figures", RESULTS_DIR]
        plot_snr(runs, args.label, args.tag, out)
        plot_baselines(runs, args.label, args.tag, out)
        plot_entropy_fidelity(runs, args.label, args.tag, out)
    if args.regularizer:
        _, runs = load_completed_runs(args.regularizer)
        plot_regularizer(runs, args.label, [args.regularizer / "figures", RESULTS_DIR])
    if args.fidelity:
        _, runs = load_completed_runs(args.fidelity)
        plan = json.loads((args.fidelity / "plan.json").read_text(encoding="utf-8"))
        plot_fidelity_tradeoff(runs, plan, [args.fidelity / "figures", RESULTS_DIR])
    if args.encoder_readout:
        _, runs = load_completed_runs(args.encoder_readout)
        plan = json.loads(
            (args.encoder_readout / "plan.json").read_text(encoding="utf-8")
        )
        plot_encoder_readout_tradeoff(
            runs, plan, [args.encoder_readout / "figures", RESULTS_DIR]
        )
    if args.merlin:
        if args.gate_reference is None:
            parser.error("--merlin needs --gate-reference")
        _, merlin_runs = load_completed_runs(args.merlin)
        _, gate_runs = load_completed_runs(args.gate_reference)
        plot_merlin_vs_gate(
            merlin_runs, gate_runs, [args.merlin / "figures", RESULTS_DIR]
        )
    if args.merlin_tuning:
        if args.tuning_analysis is None:
            parser.error("--merlin-tuning needs --tuning-analysis")
        _, runs = load_completed_runs(args.merlin_tuning)
        analysis = json.loads(args.tuning_analysis.read_text(encoding="utf-8"))
        plot_merlin_tuning(
            runs, analysis, [args.merlin_tuning / "figures", RESULTS_DIR]
        )
    if args.power:
        _, runs = load_completed_runs(args.power)
        plot_power(runs, args.label, [args.power / "figures", RESULTS_DIR])


if __name__ == "__main__":
    main()
