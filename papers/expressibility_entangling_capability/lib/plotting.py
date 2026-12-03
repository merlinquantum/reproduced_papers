"""Figures comparing reproduced descriptors with the paper (Figs. 1, 3, 4, 6-9).

Every function takes the parsed ``metrics.json`` of one run and returns a
matplotlib figure. ``save_figure`` writes it to the run directory and to the
paper's ``results/`` folder. Each figure carries a scope label (for example
"paper-accurate: 5000 pairs, 75 bins, 5 seeds") in its title so a curated copy
cannot be mistaken for a reduced run.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import paper_values as paper  # noqa: E402

# Categorical slots in fixed order (validated default palette, light mode).
SERIES_COLORS = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
)
OURS_COLOR, PAPER_COLOR = SERIES_COLORS[0], SERIES_COLORS[1]
REFERENCE_COLOR = "#666666"
TEXT_COLOR = "#191919"

PAPER_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PAPER_ROOT / "results"


def _style_axes(axes) -> None:
    axes.spines[["top", "right"]].set_visible(False)
    axes.spines[["left", "bottom"]].set_color(REFERENCE_COLOR)
    axes.tick_params(colors=REFERENCE_COLOR, labelcolor=TEXT_COLOR, labelsize=8)
    axes.grid(axis="y", color="#e5e5e5", linewidth=0.6)
    axes.set_axisbelow(True)


def load_metrics(run_dir: str | Path) -> dict:
    """Read ``metrics.json`` from a completed run directory.

    Raises
    ------
    ValueError
        If the run status is not ``COMPLETED``.
    """
    run_dir = Path(run_dir)
    status = json.loads((run_dir / "run_status.json").read_text(encoding="utf-8"))
    if status["status"] != "COMPLETED":
        raise ValueError(f"{run_dir} has status {status['status']}, not COMPLETED")
    return json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))


def scope_label(metrics: dict, n_pairs: int | None = None) -> str:
    """Scope label from the run settings: paper-accurate only at 5000 pairs, 75 bins and 5 seeds.

    ``n_pairs`` restricts the label to the pair count actually plotted. Default value is None
    (every pair count in the run).
    """
    settings = metrics["settings"]
    pairs = (
        [n_pairs]
        if n_pairs is not None
        else sorted({entry["n_pairs"] for entry in metrics["summary"]})
    )
    seeds = min(entry["n_seeds"] for entry in metrics["summary"])
    accurate = settings["n_bins"] == 75 and seeds >= 5 and 5000 in pairs
    scope = "paper-accurate" if accurate else "reduced"
    pair_text = ",".join(str(p) for p in pairs)
    low, high = settings["parameter_range"]
    range_text = (
        ""
        if np.isclose(high - low, 2 * np.pi)
        else f", params in [{low:.2f}, {high:.2f})"
    )
    return (
        f"{scope}: {pair_text} pairs, {settings['n_bins']} bins, {seeds} seeds, "
        f"{settings['haar_reference']}{range_text}"
    )


def _summary_index(metrics: dict) -> dict[tuple, dict]:
    return {
        (e["circuit"], e["n_qubits"], e["layers"], e["n_pairs"]): e
        for e in metrics["summary"]
    }


def save_figure(figure, run_dir: str | Path, file_stem: str) -> list[Path]:
    """Save ``figure`` as PNG to ``<run_dir>/figures/`` and ``results/``."""
    targets = [
        Path(run_dir) / "figures" / f"{file_stem}.png",
        RESULTS_DIR / f"{file_stem}.png",
    ]
    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(target, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return targets


def plot_fig1(metrics: dict, n_pairs: int = 5000):
    """Fig. 1c-d: single-qubit D_KL and frame potentials against the Welch bound."""
    summary = _summary_index(metrics)
    circuits = ("idle", "a", "b", "haar")
    labels = ("Idle", "Circuit A", "Circuit B", "Haar U(2)")
    ours = [summary[(c, 1, None if c == "haar" else 1, n_pairs)] for c in circuits]

    figure, (kl_axes, frame_axes) = plt.subplots(1, 2, figsize=(10, 3.8))
    positions = np.arange(len(circuits))
    width = 0.38
    kl_axes.bar(
        positions - width / 2 - 0.01,
        [e["expressibility_mean"] for e in ours],
        width,
        yerr=[e["expressibility_std"] for e in ours],
        color=OURS_COLOR,
        label="Reproduction (mean ± std)",
    )
    kl_axes.bar(
        positions + width / 2 + 0.01,
        [paper.FIG1_KL[c] for c in circuits],
        width,
        color=PAPER_COLOR,
        label="Paper",
    )
    kl_axes.set_yscale("log")
    kl_axes.set_xticks(positions, labels)
    kl_axes.set_ylabel("Expressibility D_KL (lower is more expressive)")
    kl_axes.legend(frameon=False, fontsize=8)
    _style_axes(kl_axes)

    frame_by_circuit = defaultdict(list)
    for record in metrics["records"]:
        if record["n_qubits"] == 1 and record["n_pairs"] == n_pairs:
            frame_by_circuit[record["circuit"]].append(record["frame_potentials"])
            welch = record["welch_bounds"]
    moments = np.arange(1, len(welch) + 1)
    for color, circuit, label in zip(SERIES_COLORS, circuits, labels):
        values = np.asarray(frame_by_circuit[circuit])
        frame_axes.errorbar(
            moments,
            values.mean(axis=0),
            yerr=values.std(axis=0, ddof=1),
            color=color,
            marker="o",
            ms=5,
            lw=2,
            label=label,
        )
    frame_axes.plot(
        moments, welch, color=REFERENCE_COLOR, ls="--", lw=1.5, label="Welch bound"
    )
    frame_axes.set_yscale("log")
    frame_axes.set_xticks(moments)
    frame_axes.set_xlabel("Moment t")
    frame_axes.set_ylabel("Frame potential F^(t)")
    frame_axes.legend(frameon=False, fontsize=8)
    _style_axes(frame_axes)
    figure.suptitle(
        f"Fig. 1 single qubit ({scope_label(metrics, n_pairs)})",
        fontsize=10,
        color=TEXT_COLOR,
    )
    figure.tight_layout()
    return figure


def plot_descriptor_by_layers(
    metrics: dict, metric: str, n_qubits: int = 4, n_pairs: int = 5000
):
    """Fig. 3 (``expressibility``) or Fig. 4 (``entangling_capability``): 19 templates, L = 1..5.

    Circuits are ordered as on the paper's x-axis. Table II values (L = 1) are
    overlaid as open markers.
    """
    summary = _summary_index(metrics)
    order = paper.FIG3_ORDER_L1 if metric == "expressibility" else paper.FIG4_ORDER_L1
    layer_counts = sorted(
        {
            k[2]
            for k in summary
            if k[0] in order and k[1] == n_qubits and k[3] == n_pairs
        }
    )
    figure, axes = plt.subplots(figsize=(11, 4))
    positions = np.arange(len(order))
    for color, layers in zip(SERIES_COLORS, layer_counts):
        entries = [summary[(c, n_qubits, layers, n_pairs)] for c in order]
        axes.errorbar(
            positions,
            [e[f"{metric}_mean"] for e in entries],
            yerr=[e[f"{metric}_std"] for e in entries],
            color=color,
            marker="o",
            ms=5,
            lw=0,
            elinewidth=1.5,
            label=f"L = {layers}",
        )
    table_positions = [i for i, c in enumerate(order) if c in paper.TABLE_II]
    table_index = 0 if metric == "expressibility" else 1
    axes.scatter(
        table_positions,
        [paper.TABLE_II[order[i]][table_index] for i in table_positions],
        facecolors="none",
        edgecolors=TEXT_COLOR,
        s=70,
        lw=1.2,
        label="Paper Table II (L = 1)",
        zorder=5,
    )
    if metric == "expressibility":
        haar = summary.get(("haar", n_qubits, None, n_pairs))
        if haar is not None:
            axes.axhline(
                haar["expressibility_mean"],
                color=REFERENCE_COLOR,
                ls="--",
                lw=1.2,
                label="Haar sample floor",
            )
        axes.set_yscale("log")
        axes.set_ylabel("Expressibility D_KL (lower is more expressive)")
        title = "Fig. 3 expressibility"
    else:
        haar_mean = (2**n_qubits - 2) / (2**n_qubits + 1)
        axes.axhline(
            haar_mean, color=REFERENCE_COLOR, ls="--", lw=1.2, label="<Q>_Haar"
        )
        axes.set_ylabel("Entangling capability <Q>")
        title = "Fig. 4 entangling capability"
    axes.set_xticks(positions, order)
    axes.set_xlabel("Circuit (paper x-axis order)")
    axes.legend(frameon=False, fontsize=8, ncol=4)
    _style_axes(axes)
    axes.set_title(
        f"{title}, n = {n_qubits} ({scope_label(metrics)})",
        fontsize=10,
        color=TEXT_COLOR,
    )
    figure.tight_layout()
    return figure


def plot_fig6_landscape(metrics: dict, n_qubits: int = 4, n_pairs: int = 5000):
    """Fig. 6: expressibility against entangling capability at L = 1, labelled by circuit."""
    summary = _summary_index(metrics)
    circuits = [
        k[0]
        for k in summary
        if k[1] == n_qubits and k[2] == 1 and k[3] == n_pairs and k[0].isdigit()
    ]
    figure, axes = plt.subplots(figsize=(6.5, 4.8))
    for circuit in circuits:
        entry = summary[(circuit, n_qubits, 1, n_pairs)]
        x, y = entry["entangling_capability_mean"], entry["expressibility_mean"]
        axes.scatter(x, y, color=OURS_COLOR, s=40, edgecolors="white", lw=1, zorder=4)
        axes.annotate(
            circuit,
            (x, y),
            textcoords="offset points",
            xytext=(4, 3),
            fontsize=8,
            color=TEXT_COLOR,
        )
        if circuit in paper.TABLE_II:
            paper_expr, paper_ent = paper.TABLE_II[circuit]
            axes.scatter(
                paper_ent,
                paper_expr,
                facecolors="none",
                edgecolors=PAPER_COLOR,
                s=50,
                lw=1.5,
                zorder=3,
            )
            axes.plot(
                [x, paper_ent], [y, paper_expr], color=PAPER_COLOR, lw=0.6, alpha=0.6
            )
    axes.scatter([], [], color=OURS_COLOR, s=40, label="Reproduction (L = 1)")
    axes.scatter(
        [],
        [],
        facecolors="none",
        edgecolors=PAPER_COLOR,
        s=50,
        lw=1.5,
        label="Paper Table II",
    )
    axes.set_yscale("log")
    axes.set_xlabel("Entangling capability <Q>")
    axes.set_ylabel("Expressibility D_KL (lower is more expressive)")
    axes.legend(frameon=False, fontsize=8)
    _style_axes(axes)
    axes.set_title(
        f"Fig. 6 landscape, n = {n_qubits}\n({scope_label(metrics)})",
        fontsize=10,
        color=TEXT_COLOR,
    )
    figure.tight_layout()
    return figure


def plot_fig7_widths(metrics: dict, n_pairs: int = 5000):
    """Fig. 7: descriptors at n = 6, 8 and L = 1, 2, in the paper's per-width x-axis order."""
    summary = _summary_index(metrics)
    widths = sorted({k[1] for k in summary})
    figure, grid = plt.subplots(
        len(widths), 2, figsize=(12, 3.4 * len(widths)), squeeze=False
    )
    for row, n_qubits in enumerate(widths):
        for column, (metric, orders) in enumerate(
            (
                ("expressibility", paper.FIG7_EXPR_ORDER),
                ("entangling_capability", paper.FIG7_ENT_ORDER),
            )
        ):
            axes = grid[row, column]
            order = orders[n_qubits]
            positions = np.arange(len(order))
            for color, layers in zip(SERIES_COLORS, (1, 2)):
                entries = [summary[(c, n_qubits, layers, n_pairs)] for c in order]
                axes.errorbar(
                    positions,
                    [e[f"{metric}_mean"] for e in entries],
                    yerr=[e[f"{metric}_std"] for e in entries],
                    color=color,
                    marker="o",
                    ms=5,
                    lw=0,
                    elinewidth=1.5,
                    label=f"L = {layers}",
                )
            if metric == "expressibility":
                axes.set_yscale("log")
                axes.set_ylabel("D_KL")
            else:
                axes.axhline(
                    (2**n_qubits - 2) / (2**n_qubits + 1),
                    color=REFERENCE_COLOR,
                    ls="--",
                    lw=1.2,
                    label="<Q>_Haar",
                )
                axes.set_ylabel("<Q>")
            axes.set_xticks(positions, order)
            axes.set_title(
                f"n = {n_qubits}, {metric.replace('_', ' ')}",
                fontsize=9,
                color=TEXT_COLOR,
            )
            axes.legend(frameon=False, fontsize=8)
            _style_axes(axes)
    figure.suptitle(
        f"Fig. 7 widths, paper x-axis order ({scope_label(metrics)})",
        fontsize=10,
        color=TEXT_COLOR,
    )
    figure.tight_layout()
    return figure


def plot_fig8_sample_size(metrics: dict, circuit: str = "6"):
    """Fig. 8: circuit 6 descriptors against the number of fidelity pairs, with the paper's converged values."""
    summary = _summary_index(metrics)
    widths = sorted({k[1] for k in summary if k[0] == circuit})
    figure, (expr_axes, ent_axes) = plt.subplots(1, 2, figsize=(11, 3.8))
    for color, n_qubits in zip(SERIES_COLORS, widths):
        keys = sorted(
            (k for k in summary if k[0] == circuit and k[1] == n_qubits),
            key=lambda k: k[3],
        )
        pairs = [k[3] for k in keys]
        for axes, metric in (
            (expr_axes, "expressibility"),
            (ent_axes, "entangling_capability"),
        ):
            axes.errorbar(
                pairs,
                [summary[k][f"{metric}_mean"] for k in keys],
                yerr=[summary[k][f"{metric}_std"] for k in keys],
                color=color,
                marker="o",
                ms=5,
                lw=2,
                label=f"n = {n_qubits}",
            )
        reference = paper.FIG8_CONVERGED_APPROX.get(n_qubits)
        if reference:
            expr_axes.axhline(
                reference["expr"],
                color=color,
                ls=":",
                lw=1.2,
                label=f"paper n = {n_qubits} (approx)",
            )
            ent_axes.axhline(
                reference["ent"],
                color=color,
                ls=":",
                lw=1.2,
                label=f"paper n = {n_qubits} (approx)",
            )
    expr_axes.set_yscale("log")
    expr_axes.set_ylabel("Expressibility D_KL")
    ent_axes.set_ylabel("Entangling capability <Q>")
    for axes in (expr_axes, ent_axes):
        axes.set_xscale("log")
        axes.set_xlabel("Fidelity pairs")
        axes.legend(frameon=False, fontsize=8)
        _style_axes(axes)
    figure.suptitle(
        f"Fig. 8 sample size, circuit {circuit}, L = 1 ({scope_label(metrics)})",
        fontsize=10,
        color=TEXT_COLOR,
    )
    figure.tight_layout()
    return figure


def plot_fig9_saturation(metrics: dict, n_qubits: int = 4, n_pairs: int = 5000):
    """Fig. 9: expressibility against two-qubit gate count for L = 1..10, one panel per template."""
    summary = _summary_index(metrics)
    circuits = sorted({k[0] for k in summary if k[0].isdigit()}, key=int)
    haar = summary.get(("haar", n_qubits, None, n_pairs))
    columns = 5
    rows = int(np.ceil(len(circuits) / columns))
    figure, grid = plt.subplots(
        rows, columns, figsize=(13, 2.4 * rows), sharey=True, squeeze=False
    )
    for axes, circuit in zip(grid.flat, circuits):
        keys = sorted(
            (
                k
                for k in summary
                if k[0] == circuit and k[1] == n_qubits and k[3] == n_pairs
            ),
            key=lambda k: k[2],
        )
        gates = [summary[k]["n_two_qubit_gates"] for k in keys]
        x_values = gates if any(gates) else [k[2] for k in keys]
        axes.errorbar(
            x_values,
            [summary[k]["expressibility_mean"] for k in keys],
            yerr=[summary[k]["expressibility_std"] for k in keys],
            color=OURS_COLOR,
            marker="o",
            ms=4,
            lw=2,
        )
        if haar is not None:
            axes.axhline(
                haar["expressibility_mean"], color=REFERENCE_COLOR, ls="--", lw=1
            )
        axes.axhline(paper.HAAR_BIAS_FLOOR_N4, color=PAPER_COLOR, ls=":", lw=1)
        axes.set_yscale("log")
        axes.set_title(
            f"circuit {circuit}" + ("" if any(gates) else " (x = L)"),
            fontsize=9,
            color=TEXT_COLOR,
        )
        _style_axes(axes)
    for axes in grid.flat[len(circuits) :]:
        axes.set_visible(False)
    for axes in grid[:, 0]:
        axes.set_ylabel("D_KL")
    for axes in grid[-1, :]:
        axes.set_xlabel("two-qubit gates")
    figure.legend(
        handles=[
            plt.Line2D(
                [],
                [],
                color=OURS_COLOR,
                marker="o",
                lw=2,
                label="Reproduction, L = 1..10",
            ),
            plt.Line2D(
                [], [], color=REFERENCE_COLOR, ls="--", label="Haar sample floor (ours)"
            ),
            plt.Line2D(
                [], [], color=PAPER_COLOR, ls=":", label="Haar floor (paper, 0.0039)"
            ),
        ],
        loc="lower right",
        frameon=False,
        fontsize=8,
    )
    figure.suptitle(
        f"Fig. 9 saturation, n = {n_qubits} ({scope_label(metrics)})",
        fontsize=10,
        color=TEXT_COLOR,
    )
    figure.tight_layout()
    return figure
