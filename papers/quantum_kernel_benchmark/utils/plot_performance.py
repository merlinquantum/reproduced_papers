"""Plot performance-grid sweeps in the style of paper Figs. 4 and 8.

Reads the finished studies of the sweep directories (checked complete by
``summarize_performance.load_sweeps``) and draws

* ``<label>_fig4_models.png``: paper Fig. 4 layout (Friedman, QFMNIST, two
  curves diff, hidden manifold diff), per dataset the distribution over the
  nine encoding circuits of each quantum model's test score, layer count
  chosen by the paper rule (best test score), with the RBF baselines as
  dashed lines;
* ``<label>_fig4_models_cv_rule.png``: the same with the layer count chosen
  by the cross-validation objective;
* ``<label>_figG10_train.png``: paper Fig. G10, the training scores of the
  models of ``<label>_fig4_models.png`` (layer count chosen by the test score);
* ``<label>_fig8_circuits.png``: paper Fig. 8, test score per encoding
  circuit for Friedman and two curves diff: one dataset over the layer grid
  (left) and all datasets of the family over the layer grid (right);
* ``<label>_figG12_circuits.png``: paper Fig. G12, the same for QFMNIST and
  hidden manifold diff.

Figures are saved next to the first sweep directory and in ``--out-dir``.

Example::

    python papers/quantum_kernel_benchmark/utils/plot_performance.py \\
        --config configs/performance_grid_reduced.json \\
        --sweep-dir papers/quantum_kernel_benchmark/outdir/<sweep> \\
        --out-dir papers/quantum_kernel_benchmark/results \\
        --label reduced_grid_offset0 \\
        --scope "partial (reduced grid, 30 trials), preliminary (1 seed)"
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parents[1]
for path in (REPO_ROOT, PROJECT_DIR, PROJECT_DIR / "utils"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from lib.circuits import CIRCUIT_NAMES  # noqa: E402
from summarize_performance import (  # noqa: E402
    load_config_with_defaults,
    load_sweeps,
    select_layers,
)

# Hue encodes the kernel (FQK green, PQK blue), lightness the method (KRR dark,
# SVR light). The four fills pass the dataviz palette validator on all pairs
# (lightness band, chroma, CVD separation, normal-vision floor).
MODEL_COLORS = {
    ("FQK", "KRR"): "#0f7a55",
    ("FQK", "SVR"): "#3cbf8a",
    ("PQK", "KRR"): "#184f95",
    ("PQK", "SVR"): "#5598e7",
    ("FQK", "SVC"): "#0f7a55",
    ("PQK", "SVC"): "#184f95",
}
# The RBF baselines share one hue; the method is told apart by dash and marker.
BASELINE_COLOR = "#eb6834"
BASELINE_STYLES = {
    "KRR": {"linestyle": (0, (5, 2.5)), "marker": "o"},
    "SVR": {"linestyle": (0, (1.5, 1.5)), "marker": "s"},
    "SVC": {"linestyle": (0, (5, 2.5)), "marker": "o"},
}
MODEL_ORDER = (
    ("FQK", "KRR"),
    ("FQK", "SVR"),
    ("PQK", "KRR"),
    ("PQK", "SVR"),
    ("FQK", "SVC"),
    ("PQK", "SVC"),
)
INK = "#0b0b0b"
MUTED_INK = "#52514e"
GRID = "#d9d8d4"
FAMILY_ORDER = (
    "friedman",
    "qfmnist",
    "nh3_pes",
    "two_curves_diff",
    "hidden_manifold_diff",
)
# Paper Fig. 4 panels: (family, panel title, x-axis label). NH3 is not in Fig. 4.
FIG4_PANELS = (
    ("friedman", "(a) Friedman", "# features d"),
    ("qfmnist", "(b) QFMNIST", "# features d"),
    ("two_curves_diff", "(c) two curves diff", "degree D"),
    ("hidden_manifold_diff", "(d) hidden manifold diff", "manifold dimension m"),
)
# Paper Figs. 8 and G12: (family, variable of the single dataset on the left,
# family title, variable symbol).
CIRCUIT_FIGURES = {
    "fig8": (
        ("friedman", 15, "Friedman", "d"),
        ("two_curves_diff", 13, "two curves diff", "D"),
    ),
    "figG12": (
        ("qfmnist", 15, "QFMNIST", "d"),
        ("hidden_manifold_diff", 13, "hidden manifold diff", "m"),
    ),
}
RULE_TEXT = {
    "paper_best_test": "layer count with the best test score per circuit "
    "(paper Fig. 4 rule)",
    "fair_best_cv": "layer count with the best CV objective per circuit "
    "(no test-set selection)",
}


def _metric_label(task: str, split: str = "test") -> str:
    return (
        f"{split} ROC-AUC"
        if task == "classification"
        else f"{split} MSE (targets in [0, 1])"
    )


def _model_label(kernel: str, method: str) -> str:
    return f"Q{method}-{kernel}"


def _draw_boxes(
    axis, data: list, offsets: list, width: float, kernel: str, method: str
):
    """Boxes of one model in the shared style (fill = model colour)."""
    color = MODEL_COLORS[(kernel, method)]
    median_color = "#fcfcfb" if method in ("KRR", "SVC") else INK
    axis.boxplot(
        data,
        positions=offsets,
        widths=width * 0.82,
        patch_artist=True,
        manage_ticks=False,
        boxprops={"facecolor": color, "edgecolor": color, "linewidth": 0.8},
        whiskerprops={"color": MUTED_INK, "linewidth": 0.8},
        capprops={"color": MUTED_INK, "linewidth": 0.8},
        medianprops={"color": median_color, "linewidth": 1.2},
        flierprops={
            "marker": "o",
            "markersize": 2.5,
            "markerfacecolor": "#a9a8a3",
            "markeredgecolor": "none",
        },
        zorder=2,
    )
    axis.plot(
        [],
        [],
        color=color,
        linewidth=7,
        solid_capstyle="butt",
        label=_model_label(kernel, method),
    )


def _style_axis(axis) -> None:
    axis.tick_params(colors=MUTED_INK, labelsize=8)
    for spine in axis.spines.values():
        spine.set_color(GRID)


def _draw_model_panel(
    axis, subset: pd.DataFrame, classical: pd.DataFrame, score: str = "primary"
) -> None:
    """Boxes over circuits per model and variable, RBF baselines as lines."""
    variables = sorted(subset["variable"].unique())
    models = [
        km for km in MODEL_ORDER if km in set(zip(subset["kernel"], subset["method"]))
    ]
    width = 0.84 / len(models)
    for position, (kernel, method) in enumerate(models):
        model_rows = subset[(subset["kernel"] == kernel) & (subset["method"] == method)]
        data = [
            model_rows[model_rows["variable"] == v][score].to_numpy() for v in variables
        ]
        offsets = [
            i + (position - (len(models) - 1) / 2) * width
            for i in range(len(variables))
        ]
        _draw_boxes(axis, data, offsets, width, kernel, method)
    for method in ("KRR", "SVR", "SVC"):
        points = classical[classical["method"] == method]
        if points.empty:
            continue
        by_variable = points.groupby("variable")[score].mean()
        axis.plot(
            [variables.index(v) for v in by_variable.index],
            by_variable.to_numpy(),
            color=BASELINE_COLOR,
            linewidth=1.6,
            markersize=4,
            zorder=3,
            label=f"RBF-{method}",
            **BASELINE_STYLES[method],
        )
    # Separators between variables, as in the paper; recessive.
    for boundary in range(len(variables) - 1):
        axis.axvline(boundary + 0.5, color=GRID, linewidth=0.7, zorder=0)
    axis.set_xlim(-0.5, len(variables) - 0.5)
    axis.set_xticks(range(len(variables)))
    axis.set_xticklabels(variables)


def plot_models(
    selected: pd.DataFrame,
    table: pd.DataFrame,
    scope: str,
    path: Path,
    rule: str = "paper_best_test",
    score: str = "primary",
) -> None:
    """Draw paper Fig. 4 (or G10): per family, score versus dataset complexity.

    Parameters
    ----------
    selected : pandas.DataFrame
        Output of ``summarize_performance.select_layers``.
    table : pandas.DataFrame
        Output of ``summarize_performance.load_sweeps`` (for the baselines).
    scope : str
        Result-scope label printed under the title.
    path : pathlib.Path
        Output image path.
    rule : str
        Layer-selection rule of ``selected`` to draw. Default value is
        ``"paper_best_test"``.
    score : str
        ``"primary"`` (test score, Fig. 4) or ``"primary_train"`` (training
        score of the same models, Fig. G10). Default value is ``"primary"``.
    """
    split = "training" if score == "primary_train" else "test"
    chosen = selected[selected["rule"] == rule]
    figure, axes = plt.subplots(2, 2, figsize=(15, 8.6), squeeze=False)
    for axis, (family, title, x_label) in zip(axes.flat, FIG4_PANELS):
        subset = chosen[chosen["family"] == family]
        if subset.empty:
            axis.set_visible(False)
            continue
        classical = table[(table["family"] == family) & table["circuit"].isna()]
        _draw_model_panel(axis, subset, classical, score)
        task = subset["task"].iloc[0]
        if task == "regression":
            axis.set_yscale("log")
        axis.set_xlabel(x_label, color=MUTED_INK)
        axis.set_ylabel(_metric_label(task, split), color=MUTED_INK)
        axis.set_title(title, fontsize=11, color=INK)
        _style_axis(axis)
    # One legend per row, outside the right panel, so no box is hidden.
    for row in axes:
        visible = [axis for axis in row if axis.get_visible()]
        if visible:
            visible[-1].legend(
                loc="upper left",
                bbox_to_anchor=(1.01, 1.0),
                fontsize=8,
                frameon=False,
                handlelength=2.6,
            )
    figure.suptitle(
        f"{split.capitalize()} score over the nine encoding circuits per model, "
        f"{RULE_TEXT[rule]}\nScope: {scope}",
        fontsize=10,
        color=INK,
    )
    figure.tight_layout()
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)


def _draw_circuit_panel(axis, subset: pd.DataFrame) -> None:
    """Boxes per encoding circuit and model over all rows of ``subset``."""
    models = [
        km for km in MODEL_ORDER if km in set(zip(subset["kernel"], subset["method"]))
    ]
    width = 0.84 / len(models)
    for position, (kernel, method) in enumerate(models):
        model_rows = subset[(subset["kernel"] == kernel) & (subset["method"] == method)]
        data = [
            model_rows[model_rows["circuit"] == circuit]["primary"].to_numpy()
            for circuit in CIRCUIT_NAMES
        ]
        offsets = [
            i + (position - (len(models) - 1) / 2) * width
            for i in range(len(CIRCUIT_NAMES))
        ]
        _draw_boxes(axis, data, offsets, width, kernel, method)
    for boundary in range(len(CIRCUIT_NAMES) - 1):
        axis.axvline(boundary + 0.5, color=GRID, linewidth=0.7, zorder=0)
    axis.set_xlim(-0.5, len(CIRCUIT_NAMES) - 0.5)
    axis.set_xticks(range(len(CIRCUIT_NAMES)))
    axis.set_xticklabels(CIRCUIT_NAMES, rotation=35, ha="right", fontsize=7.5)
    task = subset["task"].iloc[0]
    if task == "regression":
        axis.set_yscale("log")
    axis.set_ylabel(_metric_label(task), color=MUTED_INK)
    _style_axis(axis)


def plot_circuit_figure(
    table: pd.DataFrame, panels: tuple, scope: str, title: str, path: Path
) -> None:
    """Draw paper Fig. 8 or G12: per family, one dataset and the whole family.

    Parameters
    ----------
    table : pandas.DataFrame
        Output of ``summarize_performance.load_sweeps``.
    panels : tuple
        ``(family, single_variable, family_title, variable_symbol)`` per row
        (a value of ``CIRCUIT_FIGURES``).
    scope : str
        Result-scope label printed under the title.
    title : str
        Figure title.
    path : pathlib.Path
        Output image path.

    Raises
    ------
    ValueError
        If the single dataset of a panel is not in ``table``.
    """
    quantum = table[table["circuit"].notna()]
    figure, axes = plt.subplots(
        len(panels), 2, figsize=(15, 4.6 * len(panels)), squeeze=False
    )
    letters = iter("abcdefgh")
    for row_axes, (family, single_variable, family_title, symbol) in zip(axes, panels):
        family_rows = quantum[quantum["family"] == family]
        single_rows = family_rows[family_rows["variable"] == single_variable]
        if single_rows.empty:
            raise ValueError(f"No {family} dataset with variable {single_variable}.")
        _draw_circuit_panel(row_axes[0], single_rows)
        row_axes[0].set_title(
            f"({next(letters)}) {family_title}, {symbol}={single_variable}: "
            "over n_layers 1-8",
            fontsize=10.5,
            color=INK,
        )
        _draw_circuit_panel(row_axes[1], family_rows)
        row_axes[1].set_title(
            f"({next(letters)}) {family_title}, all "
            f"{family_rows['variable'].nunique()} datasets: over datasets and "
            "n_layers 1-8",
            fontsize=10.5,
            color=INK,
        )
        row_axes[1].legend(
            loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False
        )
    figure.suptitle(f"{title}\nScope: {scope}", fontsize=10, color=INK)
    figure.tight_layout()
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)


def main(argv: list[str] | None = None) -> None:
    """Write the performance figures."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--config", required=True, help="Sweep config relative to the paper folder"
    )
    parser.add_argument("--sweep-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument(
        "--scope", required=True, help="Result-scope label printed on the figures"
    )
    args = parser.parse_args(argv)

    table = load_sweeps(args.sweep_dir, load_config_with_defaults(args.config))
    selected = select_layers(table)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        f"{args.label}_fig4_models.png": lambda p: plot_models(
            selected, table, args.scope, p
        ),
        f"{args.label}_fig4_models_cv_rule.png": lambda p: plot_models(
            selected, table, args.scope, p, rule="fair_best_cv"
        ),
        f"{args.label}_figG10_train.png": lambda p: plot_models(
            selected, table, args.scope, p, score="primary_train"
        ),
        f"{args.label}_fig8_circuits.png": lambda p: plot_circuit_figure(
            table,
            CIRCUIT_FIGURES["fig8"],
            args.scope,
            "Test score per encoding circuit (paper Fig. 8)",
            p,
        ),
        f"{args.label}_figG12_circuits.png": lambda p: plot_circuit_figure(
            table,
            CIRCUIT_FIGURES["figG12"],
            args.scope,
            "Test score per encoding circuit (paper Fig. G12)",
            p,
        ),
    }
    for name, draw in outputs.items():
        target = args.out_dir / name
        draw(target)
        shutil.copy(target, args.sweep_dir[0] / name)


if __name__ == "__main__":
    main()
