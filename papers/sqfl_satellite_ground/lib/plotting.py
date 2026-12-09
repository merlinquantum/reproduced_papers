"""Figures for the Fig. 4, Fig. 5 and Fig. 7 analogues.

Every figure is built from structured sweep artifacts only: the sweep's
``summary.json`` for seed-level final accuracies, and each run's
``metrics.json`` (located through ``runs/<run>/overlay_config.json``) for
learning curves and decode rates. Paper values are digitised readings of the
published figures (recorded in ``LOG.md``) and are drawn as dashed reference
lines, never mixed with our data.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RESULT_LABEL = (
    "inferred-protocol (MNIST 0-3 at 4x4, inferred channel), 5 seeds, mean ± std"
)

# Readings of the published figures (accuracy in %), from LOG.md "Paper values".
PAPER_FIG4 = {
    "snr_db": [10.0, 12.5, 15.0, 17.5, 20.0],
    "Proposed": [53.9, 59.3, 59.4, 60.0, 62.0],
    "Quantum FL": [51.9, 56.9, 57.7, 58.9, 61.6],
    "Classical SlimFL": [35.2, 44.7, 52.2, 52.8, 59.5],
}
PAPER_FIG5_FINAL = {"Proposed": 63.1, "Quantum FL": 62.7, "Classical SlimFL": 59.4}
PAPER_FIG7 = {
    "alpha": [0.1, 0.5, 1.0, 10.0],
    "Proposed": [58.9, 59.8, 62.8, 63.4],
    "Quantum FL": [58.3, 58.0, 58.9, 63.0],
    "Classical SlimFL": [44.5, 44.9, 46.0, 59.5],
    "Standalone": [24.7, 25.2, 43.0, 58.3],
}

METHOD_STYLE = {
    "Proposed": {"color": "#1f5fbf", "marker": "o"},
    "Quantum FL": {"color": "#d9822b", "marker": "s"},
    "Classical SlimFL": {"color": "#2e8b57", "marker": "^"},
    "Classical single": {"color": "#8a8a8a", "marker": "v"},
    "Standalone": {"color": "#a23b72", "marker": "D"},
    "Linear (lr 0.03)": {"color": "#555555", "marker": "x"},
    "Linear (lr 0.01)": {"color": "#999999", "marker": "x"},
}
# SC/SD message order (Eq. 21): message 1 is the base (pole, or the narrow
# slimmable sub-network), message 2 the refinement (angles, or the wide part).
# metrics.json stores decode rates as a name-keyed dict, so order by name here.
MESSAGE_ORDER = {"pole": 1, "angle": 2, "narrow": 1, "wide": 2}

THRESHOLD_PANELS = (
    ("literal", {"channel.threshold_mode": "literal"}),
    (
        "normalized u'=1",
        {"channel.threshold_mode": "normalized", "channel.normalized_rate": 1.0},
    ),
    (
        "normalized u'=2",
        {"channel.threshold_mode": "normalized", "channel.normalized_rate": 2.0},
    ),
    (
        "normalized u'=3",
        {"channel.threshold_mode": "normalized", "channel.normalized_rate": 3.0},
    ),
)


def load_summary(sweep_dir: Path) -> dict[str, Any]:
    """Load a sweep summary and require a complete sweep.

    Raises
    ------
    ValueError
        If the sweep verdict is not ``COMPLETE SWEEP``.
    """
    summary = json.loads((Path(sweep_dir) / "summary.json").read_text())
    if summary["verdict"] != "COMPLETE SWEEP":
        raise ValueError(
            f"{sweep_dir}: verdict {summary['verdict']}, expected COMPLETE SWEEP"
        )
    return summary


def _matches(candidate: dict[str, Any], candidate_filter: dict[str, Any]) -> bool:
    for key, value in candidate_filter.items():
        if value is None:
            if key in candidate:
                return False
        elif candidate.get(key) != value:
            return False
    return True


def find_row(
    summary: dict[str, Any], candidate_filter: dict[str, Any]
) -> dict[str, Any]:
    """Return the single summary row whose candidate matches the filter.

    A filter value of None requires the key to be absent from the candidate.

    Raises
    ------
    ValueError
        If zero or several rows match.
    """
    rows = [
        row for row in summary["rows"] if _matches(row["candidate"], candidate_filter)
    ]
    if len(rows) != 1:
        raise ValueError(
            f"Filter {candidate_filter} matched {len(rows)} rows, expected 1"
        )
    return rows[0]


def load_run_metrics(
    sweep_dir: Path, candidate_filter: dict[str, Any]
) -> list[dict[str, Any]]:
    """Load ``metrics.json`` of every run of the matching candidate, one per seed.

    Raises
    ------
    ValueError
        If a run directory does not hold exactly one ``run_*/metrics.json``.
    """
    metrics = []
    for run_dir in sorted((Path(sweep_dir) / "runs").iterdir()):
        overlay = json.loads((run_dir / "overlay_config.json").read_text())
        if not _matches(overlay["sweep"]["candidate"], candidate_filter):
            continue
        metric_paths = list(run_dir.glob("run_*/metrics.json"))
        if len(metric_paths) != 1:
            raise ValueError(
                f"{run_dir}: expected one run_*/metrics.json, found {len(metric_paths)}"
            )
        metrics.append(json.loads(metric_paths[0].read_text()))
    return sorted(metrics, key=lambda m: m["seed"])


def _save(figure: plt.Figure, name: str, output_dirs: list[Path]) -> list[Path]:
    paths = []
    for directory in output_dirs:
        directory.mkdir(parents=True, exist_ok=True)
        for suffix in (".png", ".pdf"):
            path = directory / f"{name}{suffix}"
            figure.savefig(path, dpi=150, bbox_inches="tight")
            paths.append(path)
    plt.close(figure)
    return paths


def _errorline(axis, x, row: dict[str, Any], label: str, **extra) -> None:
    style = METHOD_STYLE[label]
    axis.errorbar(
        x,
        100 * np.array(row["mean"]),
        yerr=100 * np.array(row["std"]),
        label=label,
        capsize=3,
        linewidth=1.5,
        markersize=5,
        **style,
        **extra,
    )


def plot_fig4(sweep_dir: Path, output_dirs: list[Path]) -> list[Path]:
    """E1: final test accuracy vs SNR, one panel per threshold variant, plus decode rates."""
    summary = load_summary(sweep_dir)
    snrs = PAPER_FIG4["snr_db"]
    methods = {
        "Proposed": {"config": "configs/e1_proposed_original.json"},
        "Quantum FL": {"config": "configs/e1_quantum_fl_original.json"},
        "Classical SlimFL": {
            "config": "configs/e1_classical_slimfl_classical.json",
            "federated.scheme": None,
        },
        "Classical single": {
            "config": "configs/e1_classical_slimfl_classical.json",
            "federated.scheme": "single_message",
        },
    }
    figure, axes = plt.subplots(1, 4, figsize=(17, 4.2), sharey=True)
    for axis, (panel, threshold) in zip(axes, THRESHOLD_PANELS, strict=True):
        for label, method in methods.items():
            rows = [
                find_row(summary, {**method, **threshold, "channel.avg_snr_db": snr})
                for snr in snrs
            ]
            _errorline(
                axis,
                snrs,
                {
                    "mean": [r["test_mean"] for r in rows],
                    "std": [r["test_std"] for r in rows],
                },
                label,
            )
        for label in ("Proposed", "Quantum FL", "Classical SlimFL"):
            axis.plot(
                snrs,
                PAPER_FIG4[label],
                linestyle="--",
                linewidth=1,
                color=METHOD_STYLE[label]["color"],
                alpha=0.6,
            )
        axis.axhline(25, color="black", linewidth=0.6, linestyle=":")
        axis.set_title(f"threshold: {panel}")
        axis.set_xlabel("average SNR (dB)")
        axis.set_xticks(snrs)
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("final test accuracy (%)")
    axes[0].set_ylim(0, 100)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(
        plt.Line2D([], [], color="black", linestyle="--", linewidth=1, alpha=0.6)
    )
    labels.append("paper Fig. 4 (dashed, colour = method)")
    figure.legend(
        handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.08)
    )
    figure.suptitle(
        f"Fig. 4 analogue: accuracy vs SNR (alpha 100, round 100). {RESULT_LABEL}",
        fontsize=10,
    )
    paths = _save(figure, "fig4_accuracy_vs_snr", output_dirs)

    # Mean per-round decode rate of the second message (angle / remaining
    # weights) for the SC/SD methods, which explains the low-SNR collapse.
    figure, axes = plt.subplots(1, 4, figsize=(17, 3.8), sharey=True)
    for axis, (panel, threshold) in zip(axes, THRESHOLD_PANELS, strict=True):
        for label in ("Proposed", "Classical SlimFL", "Quantum FL", "Classical single"):
            per_snr = {"first": [], "second": []}
            for snr in snrs:
                runs = load_run_metrics(
                    sweep_dir,
                    {**methods[label], **threshold, "channel.avg_snr_db": snr},
                )
                ordered = [
                    sorted(run["decode_rates"], key=MESSAGE_ORDER.__getitem__)
                    for run in runs
                ]
                per_snr["first"].append(
                    np.mean(
                        [run["decode_rates"][o[0]] for run, o in zip(runs, ordered)]
                    )
                )
                per_snr["second"].append(
                    np.mean(
                        [run["decode_rates"][o[1]] for run, o in zip(runs, ordered)]
                    )
                )
            style = METHOD_STYLE[label]
            axis.plot(
                snrs,
                per_snr["second"],
                label=f"{label}: message 2"
                if label in ("Proposed", "Classical SlimFL")
                else f"{label}: single message",
                **style,
            )
            if label in ("Proposed", "Classical SlimFL"):
                axis.plot(
                    snrs,
                    per_snr["first"],
                    linestyle="--",
                    color=style["color"],
                    alpha=0.6,
                    label=f"{label}: message 1",
                )
        axis.set_title(f"threshold: {panel}")
        axis.set_xlabel("average SNR (dB)")
        axis.set_xticks(snrs)
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("decode rate (device-rounds)")
    axes[0].set_ylim(-0.05, 1.05)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        ncol=6,
        bbox_to_anchor=(0.5, -0.12),
        fontsize=8,
    )
    figure.suptitle(
        f"E1 decode rates per message (alpha 100). {RESULT_LABEL}", fontsize=10
    )
    return paths + _save(figure, "fig4_decode_rates", output_dirs)


def plot_fig5(sweep_dir: Path, output_dirs: list[Path]) -> list[Path]:
    """E2: learning curves (mean ± std over seeds) and final-accuracy bars with E4 ablations."""
    summary = load_summary(sweep_dir)
    sixteen = {"dataset.image_shape": None}
    curves = {
        "Proposed": {"config": "configs/e2_proposed_original.json", **sixteen},
        "Quantum FL": {"config": "configs/e2_quantum_fl_original.json", **sixteen},
        "Classical SlimFL": {"config": "configs/e2_classical_slimfl_classical.json"},
        "Linear (lr 0.03)": {
            "config": "configs/e2_linear_classical.json",
            "training.lr": 0.03,
        },
        "Linear (lr 0.01)": {
            "config": "configs/e2_linear_classical.json",
            "training.lr": 0.01,
        },
    }
    figure, (curve_axis, bar_axis) = plt.subplots(
        1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [3, 2]}
    )
    for label, method in curves.items():
        runs = load_run_metrics(sweep_dir, method)
        rounds = np.array(runs[0]["history"]["round"])
        accuracy = 100 * np.array([run["history"]["test_accuracy"] for run in runs])
        mean, std = accuracy.mean(axis=0), accuracy.std(axis=0, ddof=1)
        style = METHOD_STYLE[label]
        curve_axis.plot(
            rounds, mean, color=style["color"], label=f"{label} (n={len(runs)})"
        )
        curve_axis.fill_between(
            rounds, mean - std, mean + std, color=style["color"], alpha=0.15
        )
        if label in PAPER_FIG5_FINAL:
            curve_axis.axhline(
                PAPER_FIG5_FINAL[label],
                color=style["color"],
                linestyle="--",
                linewidth=1,
                alpha=0.6,
            )
    curve_axis.axhline(25, color="black", linewidth=0.6, linestyle=":")
    curve_axis.set_xlabel("communication round")
    curve_axis.set_ylabel("test accuracy (%)")
    curve_axis.set_ylim(20, 100)
    curve_axis.grid(alpha=0.3)
    curve_axis.legend(
        fontsize=8,
        loc="lower right",
        title="dashed: paper Fig. 5 final",
        title_fontsize=8,
    )
    curve_axis.set_title("learning curves, alpha 100, 20 dB, literal threshold")

    bars = {
        "Proposed": curves["Proposed"],
        "Quantum FL": curves["Quantum FL"],
        "Classical SlimFL w4": curves["Classical SlimFL"],
        "Linear lr 0.03": curves["Linear (lr 0.03)"],
        "Linear lr 0.01": curves["Linear (lr 0.01)"],
        "E4 joint": {"config": "configs/e4_joint_original.json"},
        "E4 angle-only": {"config": "configs/e4_angle_only_original.json"},
        "Proposed 8-feat": {
            "config": "configs/e2_proposed_original.json",
            "dataset.image_shape": [4, 2],
        },
        "Quantum FL 8-feat": {
            "config": "configs/e2_quantum_fl_original.json",
            "dataset.image_shape": [4, 2],
        },
    }
    for position, (label, method) in enumerate(bars.items()):
        row = find_row(summary, method)
        values = 100 * np.array(row["test_values"])
        bar_axis.bar(
            position,
            values.mean(),
            yerr=values.std(ddof=1),
            capsize=3,
            color="#c9d6ea"
            if "Linear" not in label and "Classical" not in label
            else "#d8e8d8",
            edgecolor="black",
            linewidth=0.6,
        )
        bar_axis.scatter(
            np.full(values.shape, position), values, s=10, color="black", zorder=3
        )
    for label, value in PAPER_FIG5_FINAL.items():
        position = {"Proposed": 0, "Quantum FL": 1, "Classical SlimFL": 2}[label]
        bar_axis.scatter(
            position,
            value,
            marker="_",
            s=400,
            color="red",
            zorder=4,
            label="paper Fig. 5" if position == 0 else None,
        )
    bar_axis.set_xticks(
        range(len(bars)), list(bars), rotation=40, ha="right", fontsize=8
    )
    bar_axis.set_ylabel("final test accuracy (%)")
    bar_axis.set_ylim(50, 100)
    bar_axis.grid(axis="y", alpha=0.3)
    bar_axis.legend(fontsize=8, loc="upper left")
    bar_axis.set_title("round-100 accuracy per seed (dots), with E4 and encoder checks")
    figure.suptitle(f"Fig. 5 analogue. {RESULT_LABEL}", fontsize=10)
    return _save(figure, "fig5_learning_curves_and_final", output_dirs)


def plot_fig7(sweep_dir: Path, output_dirs: list[Path]) -> list[Path]:
    """E3: final test accuracy vs Dirichlet alpha, literal and u'=2 thresholds at 20 dB."""
    summary = load_summary(sweep_dir)
    alphas = PAPER_FIG7["alpha"]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for axis, panel in zip(axes, ("literal", "normalized u'=2"), strict=True):
        threshold = dict(THRESHOLD_PANELS)[panel]
        methods = {
            "Proposed": {"config": "configs/e3_proposed_original.json", **threshold},
            "Quantum FL": {
                "config": "configs/e3_quantum_fl_original.json",
                **threshold,
            },
            "Classical SlimFL": {
                "config": "configs/e3_classical_slimfl_classical.json",
                **threshold,
            },
            "Standalone": {"config": "configs/e3_standalone_original.json"},
        }
        for label, method in methods.items():
            rows = [
                find_row(summary, {**method, "dataset.dirichlet_alpha": a})
                for a in alphas
            ]
            _errorline(
                axis,
                alphas,
                {
                    "mean": [r["test_mean"] for r in rows],
                    "std": [r["test_std"] for r in rows],
                },
                label,
            )
            axis.plot(
                alphas,
                PAPER_FIG7[label],
                linestyle="--",
                linewidth=1,
                color=METHOD_STYLE[label]["color"],
                alpha=0.6,
            )
        axis.axhline(25, color="black", linewidth=0.6, linestyle=":")
        axis.set_xscale("log")
        axis.set_xticks(alphas, [f"{a:g}" for a in alphas])
        axis.set_xlabel("Dirichlet alpha (smaller = more non-IID)")
        axis.set_title(
            f"20 dB, threshold: {panel}"
            + (" (Standalone: no channel)" if panel == "literal" else "")
        )
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("final test accuracy (%)")
    axes[0].set_ylim(0, 100)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(
        plt.Line2D([], [], color="black", linestyle="--", linewidth=1, alpha=0.6)
    )
    labels.append("paper Fig. 7 (dashed)")
    figure.legend(
        handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.08)
    )
    figure.suptitle(
        f"Fig. 7 analogue: accuracy vs non-IIDness (round 100). {RESULT_LABEL}",
        fontsize=10,
    )
    return _save(figure, "fig7_accuracy_vs_alpha", output_dirs)


PHOTONIC_RESULT_LABEL = (
    "Phase 4 MerLin adaptation (simulated, exact autograd), 5 seeds, mean ± std"
)
# Colour = model family, line style / hatch = federated method.
PHOTONIC_MODELS = {
    "gate sQNN": {"color": "#333333", "suffix": "original"},
    "photonic dual-rail (unbunched)": {
        "color": "#1f77b4",
        "suffix": "merlin",
        "space": "unbunched",
    },
    "photonic dual-rail (fock)": {
        "color": "#7fb3e0",
        "suffix": "merlin",
        "space": "fock",
    },
    "photonic pair-mixing (fock)": {"color": "#c0392b", "suffix": "mixing"},
}


def _final_accuracies(
    sweep_dir: Path, candidate_filter: dict[str, Any], expected_runs: int = 5
) -> np.ndarray:
    """Final test accuracies (%) of one candidate, one value per seed.

    Raises
    ------
    ValueError
        If the candidate does not have exactly ``expected_runs`` runs.
    """
    runs = load_run_metrics(sweep_dir, candidate_filter)
    if len(runs) != expected_runs:
        raise ValueError(
            f"{sweep_dir}: filter {candidate_filter} matched {len(runs)} runs, expected {expected_runs}"
        )
    return 100.0 * np.array([run["final_test_accuracy"] for run in runs])


def _model_filter(model: dict[str, Any]) -> dict[str, Any]:
    return {"model.computation_space": model["space"]} if "space" in model else {}


def plot_photonic(
    sweeps: dict[str, dict[str, Path]], output_dirs: list[Path]
) -> list[Path]:
    """Compare the gate sQNN with both MerLin adaptations on E2, E1 and E3.

    Parameters
    ----------
    sweeps : dict[str, dict[str, Path]]
        ``sweeps[experiment][family]`` is a completed sweep directory, with
        experiment in ``{"e1", "e2", "e3"}`` and family in
        ``{"gate", "dual_rail", "mixing"}``. The dual-rail E2 sweep holds both
        the unbunched and the fock runs; its E1 and E3 sweeps are unbunched only.
    output_dirs : list[Path]
        Directories that receive ``photonic_comparison.{png,pdf}``.

    Returns
    -------
    list[Path]
        Written figure paths.
    """
    family_of = {"original": "gate", "merlin": "dual_rail", "mixing": "mixing"}
    figure, axes = plt.subplots(1, 4, figsize=(20, 4.6))

    # E2 (Fig. 5 analogue): round-100 accuracy per model, Proposed and Quantum FL.
    bar_axis = axes[0]
    for position, model in enumerate(PHOTONIC_MODELS.values()):
        sweep_dir = sweeps["e2"][family_of[model["suffix"]]]
        for offset, (method, hatch) in enumerate(
            (("proposed", ""), ("quantum_fl", "//"))
        ):
            extra = (
                {"dataset.image_shape": None}
                if model["suffix"] == "original"
                else _model_filter(model)
            )
            values = _final_accuracies(
                sweep_dir,
                {"config": f"configs/e2_{method}_{model['suffix']}.json", **extra},
            )
            x = position + 0.38 * (offset - 0.5)
            bar_axis.bar(
                x,
                values.mean(),
                width=0.36,
                color=model["color"],
                hatch=hatch,
                alpha=0.85,
                edgecolor="white",
                yerr=values.std(ddof=1),
                capsize=3,
            )
            bar_axis.scatter(
                np.full(values.size, x), values, s=8, color="black", zorder=3
            )
    bar_axis.set_xticks(
        range(len(PHOTONIC_MODELS)),
        ["gate\nsQNN", "dual-rail\nunbunched", "dual-rail\nfock", "pair-mixing\nfock"],
        fontsize=8,
    )
    bar_axis.set_ylim(50, 90)
    bar_axis.set_ylabel("final test accuracy (%)")
    bar_axis.set_title(
        "E2: 20 dB, literal threshold\n(plain = Proposed, hatched = Quantum FL)",
        fontsize=9,
    )
    bar_axis.grid(axis="y", alpha=0.3)

    # E1 (Fig. 4 analogue): Proposed and Quantum FL vs SNR, normalized thresholds.
    snrs = PAPER_FIG4["snr_db"]
    for axis, rate in zip(axes[1:3], (2.0, 3.0), strict=True):
        for name, model in PHOTONIC_MODELS.items():
            if model.get("space") == "fock" and model["suffix"] == "merlin":
                continue  # dual-rail E1 was run unbunched only
            sweep_dir = sweeps["e1"][family_of[model["suffix"]]]
            for method, linestyle in (("proposed", "-"), ("quantum_fl", "--")):
                cell = {
                    "config": f"configs/e1_{method}_{model['suffix']}.json",
                    "channel.threshold_mode": "normalized",
                    "channel.normalized_rate": rate,
                    "channel.power_split": None,
                }
                values = [
                    _final_accuracies(sweep_dir, {**cell, "channel.avg_snr_db": snr})
                    for snr in snrs
                ]
                axis.errorbar(
                    snrs,
                    [v.mean() for v in values],
                    yerr=[v.std(ddof=1) for v in values],
                    color=model["color"],
                    linestyle=linestyle,
                    marker="o",
                    markersize=4,
                    capsize=2,
                    label=f"{name}: {'Proposed' if method == 'proposed' else 'Quantum FL'}",
                )
        axis.axhline(25, color="black", linewidth=0.6, linestyle=":")
        axis.set_ylim(0, 100)
        axis.set_xlabel("average SNR (dB)")
        axis.set_title(f"E1: alpha 100, normalized threshold u'={rate:g}", fontsize=9)
        axis.grid(alpha=0.3)

    # E3 (Fig. 7 analogue): Proposed and Standalone vs Dirichlet alpha, literal threshold, 20 dB.
    alphas = PAPER_FIG7["alpha"]
    e3_axis = axes[3]
    for model in PHOTONIC_MODELS.values():
        if model.get("space") == "fock" and model["suffix"] == "merlin":
            continue  # dual-rail E3 was run unbunched only
        sweep_dir = sweeps["e3"][family_of[model["suffix"]]]
        for method, linestyle in (("proposed", "-"), ("standalone", ":")):
            cell = {"config": f"configs/e3_{method}_{model['suffix']}.json"}
            if method == "proposed":
                cell["channel.threshold_mode"] = "literal"
            values = [
                _final_accuracies(sweep_dir, {**cell, "dataset.dirichlet_alpha": a})
                for a in alphas
            ]
            e3_axis.errorbar(
                alphas,
                [v.mean() for v in values],
                yerr=[v.std(ddof=1) for v in values],
                color=model["color"],
                linestyle=linestyle,
                marker="o",
                markersize=4,
                capsize=2,
            )
    e3_axis.axhline(25, color="black", linewidth=0.6, linestyle=":")
    e3_axis.set_xscale("log")
    e3_axis.set_xticks(alphas, [f"{a:g}" for a in alphas])
    e3_axis.set_ylim(0, 100)
    e3_axis.set_xlabel("Dirichlet alpha (smaller = more non-IID)")
    e3_axis.set_title(
        "E3: 20 dB, literal threshold\n(solid = Proposed, dotted = Standalone)",
        fontsize=9,
    )
    e3_axis.grid(alpha=0.3)

    handles, labels = axes[1].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, -0.13),
        fontsize=8,
    )
    figure.suptitle(
        f"Gate sQNN vs MerLin adaptations. {PHOTONIC_RESULT_LABEL}. "
        "Pair-mixing uses lr 0.03, the others lr 0.01.",
        fontsize=10,
    )
    return _save(figure, "photonic_comparison", output_dirs)


PHASE5_STYLE = {
    "gate sQNN Proposed": {"color": "#333333", "short": "gate sQNN\n(82)"},
    "photonic dual-rail Proposed (unbunched)": {
        "color": "#1f77b4",
        "short": "dual-rail\nunbunched\n(82)",
    },
    "photonic dual-rail Proposed (fock)": {
        "color": "#7fb3e0",
        "short": "dual-rail\nfock\n(82)",
    },
    "photonic pair-mixing Proposed (fock)": {
        "color": "#c0392b",
        "short": "pair-\nmixing\nfock (82)",
    },
    "SlimMLP w4 (SC/SD)": {"color": "#2e8b57", "short": "SlimMLP\nw4\n(88)"},
    "linear softmax (lr 0.03)": {"color": "#8a8a8a", "short": "linear\n(68)"},
}


def plot_phase5(comparison_path: Path, output_dirs: list[Path]) -> list[Path]:
    """Draw the Phase 5 comparison from ``phase5_comparison.json``.

    Parameters
    ----------
    comparison_path : Path
        Output of ``utils/compare_phase5.py``.
    output_dirs : list[Path]
        Directories that receive ``phase5_comparison.{png,pdf}``.

    Returns
    -------
    list[Path]
        Written figure paths.
    """
    cells = json.loads(Path(comparison_path).read_text())["cells"]
    figure, axes = plt.subplots(1, 4, figsize=(20, 4.6))

    bar_axis = axes[0]
    for position, (system, style) in enumerate(PHASE5_STYLE.items()):
        data = cells["E2"][system]
        values = 100.0 * np.array([data["per_seed"][str(seed)] for seed in range(5)])
        bar_axis.bar(
            position,
            values.mean(),
            color=style["color"],
            alpha=0.85,
            yerr=values.std(ddof=1),
            capsize=3,
        )
        bar_axis.scatter(
            np.full(values.size, position), values, s=8, color="black", zorder=3
        )
    bar_axis.set_xticks(
        range(len(PHASE5_STYLE)),
        [s["short"] for s in PHASE5_STYLE.values()],
        fontsize=7,
    )
    bar_axis.set_ylim(50, 100)
    bar_axis.set_ylabel("final test accuracy (%)")
    bar_axis.set_title(
        "E2 (C2): alpha 100, 20 dB\n(trainable parameters in brackets)", fontsize=9
    )
    bar_axis.grid(axis="y", alpha=0.3)

    line_systems = (
        "gate sQNN Proposed",
        "photonic dual-rail Proposed (unbunched)",
        "photonic pair-mixing Proposed (fock)",
        "SlimMLP w4 (SC/SD)",
    )
    snrs = (10, 12.5, 15, 17.5, 20)
    for axis, rate in zip(axes[1:3], (2, 3), strict=True):
        for system in line_systems:
            rows = [cells[f"E1 u'={rate}, {snr:g} dB"][system] for snr in snrs]
            axis.errorbar(
                snrs,
                [100 * r["mean"] for r in rows],
                yerr=[100 * r["std"] for r in rows],
                color=PHASE5_STYLE[system]["color"],
                marker="o",
                markersize=4,
                capsize=2,
                label=system,
            )
        axis.axhline(25, color="black", linewidth=0.6, linestyle=":")
        axis.set_ylim(0, 100)
        axis.set_xlabel("average SNR (dB)")
        axis.set_title(f"E1 (C1): SC/SD, normalized threshold u'={rate}", fontsize=9)
        axis.grid(alpha=0.3)

    alphas = (0.1, 0.5, 1, 10)
    e3_axis = axes[3]
    for system in line_systems:
        rows = [cells[f"E3 alpha {alpha:g}"][system] for alpha in alphas]
        e3_axis.errorbar(
            alphas,
            [100 * r["mean"] for r in rows],
            yerr=[100 * r["std"] for r in rows],
            color=PHASE5_STYLE[system]["color"],
            marker="o",
            markersize=4,
            capsize=2,
        )
    e3_axis.axhline(25, color="black", linewidth=0.6, linestyle=":")
    e3_axis.set_xscale("log")
    e3_axis.set_xticks(alphas, [f"{a:g}" for a in alphas])
    e3_axis.set_ylim(0, 100)
    e3_axis.set_xlabel("Dirichlet alpha (smaller = more non-IID)")
    e3_axis.set_title("E3 (C3): Proposed, 20 dB, literal threshold", fontsize=9)
    e3_axis.grid(alpha=0.3)

    handles, labels = axes[1].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.08),
        fontsize=8,
    )
    figure.suptitle(
        "Phase 5: sQNN (gate), MerLin adaptations (simulated) and classical baselines. "
        f"{RESULT_LABEL}. Pair-mixing is a post-hoc variant (lr 0.03).",
        fontsize=10,
    )
    return _save(figure, "phase5_comparison", output_dirs)
