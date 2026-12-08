"""Spearman correlations between hyperparameters and test scores (paper Figs. 7, G11).

For every dataset family and quantum model, the rows of all studies of the
family (every dataset, encoding circuit and layer count, one tuned model per
study) enter one Spearman matrix over the test score, ``n_layers``, the
regularization (lambda for KRR, C for SVR / SVC), epsilon (SVR), the outer
kernel's gamma (PQK) and the feature width w_e (paper Eq. 9). As in the paper,
coefficients are drawn in the lower triangle and p-values in the upper
triangle, with p <= 0.05 marked.

Writes to ``--out-dir``:

* ``<label>_correlations.csv``: one row per family, model and variable pair
  (coefficient, p-value, number of studies);
* ``<label>_fig7_correlations_qfmnist.png``: paper Fig. 7 (QFMNIST);
* ``<label>_figG11_correlations.png``: paper Fig. G11 (the other families);
* ``<label>_fig7_vs_paper.csv``: our QFMNIST values next to the values
  printed in paper Fig. 7.

Example::

    python papers/quantum_kernel_benchmark/utils/plot_correlations.py \\
        --config configs/performance_grid_original.json \\
        --sweep-dir papers/quantum_kernel_benchmark/outdir/<sweep> [...] \\
        --out-dir papers/quantum_kernel_benchmark/results \\
        --label original_grid_offset0 --scope "full grid, 1 seed"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parents[1]
for path in (REPO_ROOT, PROJECT_DIR, PROJECT_DIR / "utils"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from summarize_performance import load_config_with_defaults, load_sweeps  # noqa: E402

SIGNIFICANCE_LEVEL = 0.05
# Result-row columns and their labels in the paper's notation.
VARIABLE_LABELS = {
    "score": None,  # MSE or ROC-AUC, set per task
    "num_layers": "n_layers",
    "num_photons": "n_photons",
    "param_alpha": "λ",
    "param_C": "C",
    "param_epsilon": "ε",
    "param_outer_gamma": "γ",
    "feature_width": "w_e",
}
FAMILY_TITLES = {
    "friedman": "Friedman",
    "qfmnist": "QFMNIST",
    "nh3_pes": "NH3-PES",
    "two_curves_diff": "two curves diff",
    "hidden_manifold_diff": "hidden manifold diff",
}
# Panel rows of the figures, as in the paper. Fig. G11 is 3 x 4: Friedman,
# NH3-PES, then the two classification families (two SVC models each) share
# the last row.
FIG7_ROWS = (("qfmnist",),)
G11_ROWS = (
    ("friedman",),
    ("nh3_pes",),
    ("two_curves_diff", "hidden_manifold_diff"),
)
MODEL_ORDER = (
    ("FQK", "KRR"),
    ("FQK", "SVR"),
    ("PQK", "KRR"),
    ("PQK", "SVR"),
    ("FQK", "SVC"),
    ("PQK", "SVC"),
)
# Diverging blue <-> red with a neutral gray midpoint (dataviz reference ramps).
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#2a78d6", "#f0efec", "#e34948"]
)
SIGNIFICANT_FILL = "#d6efd6"
INK = "#0b0b0b"
MUTED_INK = "#52514e"
GRID = "#d9d8d4"

# Paper Fig. 7 (QFMNIST), read from the PDF text layer: (row, column) ->
# (coefficient, p-value), with the variables in the paper's order.
PAPER_FIG7 = {
    ("FQK", "KRR"): {
        ("num_layers", "score"): (-0.07, 0.03),
        ("param_alpha", "score"): (0.29, 4e-20),
        ("feature_width", "score"): (-0.03, 0.3),
        ("param_alpha", "num_layers"): (-0.12, 3e-4),
        ("feature_width", "num_layers"): (-0.29, 8e-21),
        ("feature_width", "param_alpha"): (0.33, 1e-25),
    },
    ("FQK", "SVR"): {
        ("num_layers", "score"): (-0.10, 0.003),
        ("param_C", "score"): (0.01, 0.7),
        ("param_epsilon", "score"): (0.23, 1e-12),
        ("feature_width", "score"): (0.02, 0.7),
        ("param_C", "num_layers"): (0.14, 3e-5),
        ("param_epsilon", "num_layers"): (-0.11, 0.001),
        ("feature_width", "num_layers"): (-0.23, 4e-13),
        ("param_epsilon", "param_C"): (0.01, 0.8),
        ("feature_width", "param_C"): (-0.27, 4e-17),
        ("feature_width", "param_epsilon"): (0.04, 0.4),
    },
    ("PQK", "KRR"): {
        ("num_layers", "score"): (-0.05, 0.1),
        ("param_alpha", "score"): (0.44, 4e-49),
        ("param_outer_gamma", "score"): (-0.06, 0.07),
        ("feature_width", "score"): (0.15, 1e-6),
        ("param_alpha", "num_layers"): (-0.04, 0.2),
        ("param_outer_gamma", "num_layers"): (-0.10, 0.002),
        ("feature_width", "num_layers"): (-0.10, 0.003),
        ("param_outer_gamma", "param_alpha"): (-0.07, 0.03),
        ("feature_width", "param_alpha"): (0.15, 2e-6),
        ("feature_width", "param_outer_gamma"): (-0.40, 3e-39),
    },
    ("PQK", "SVR"): {
        ("num_layers", "score"): (-0.04, 0.3),
        ("param_C", "score"): (-0.14, 1e-5),
        ("param_epsilon", "score"): (0.18, 1e-7),
        ("param_outer_gamma", "score"): (0.26, 4e-17),
        ("feature_width", "score"): (0.26, 2e-17),
        ("param_C", "num_layers"): (0.08, 0.03),
        ("param_epsilon", "num_layers"): (0.03, 0.5),
        ("param_outer_gamma", "num_layers"): (-0.08, 0.03),
        ("feature_width", "num_layers"): (-0.06, 0.08),
        ("param_epsilon", "param_C"): (0.07, 0.04),
        ("param_outer_gamma", "param_C"): (-0.01, 0.9),
        ("feature_width", "param_C"): (0.03, 0.5),
        ("param_outer_gamma", "param_epsilon"): (0.02, 0.5),
        ("feature_width", "param_epsilon"): (0.03, 0.5),
        ("feature_width", "param_outer_gamma"): (-0.47, 2e-54),
    },
}


def model_variables(kernel: str, method: str, with_photons: bool = False) -> list[str]:
    """Return the matrix variables of one model in the paper's order.

    Parameters
    ----------
    kernel : str
        ``"FQK"`` or ``"PQK"``.
    method : str
        ``"KRR"``, ``"SVR"`` or ``"SVC"``.
    with_photons : bool
        Add the photon number after ``n_layers`` (MerLin photonic grid,
        where it is a design variable like the layer count). Default value
        is False.

    Returns
    -------
    list of str
        Result-row columns, the test score first and w_e last.
    """
    variables = ["score", "num_layers"]
    if with_photons:
        variables.append("num_photons")
    variables.append("param_alpha" if method == "KRR" else "param_C")
    if method == "SVR":
        variables.append("param_epsilon")
    if kernel == "PQK":
        variables.append("param_outer_gamma")
    variables.append("feature_width")
    return variables


def correlation_matrices(
    rows: pd.DataFrame, variables: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Spearman coefficients and p-values between the given columns.

    Parameters
    ----------
    rows : pandas.DataFrame
        One row per study; must contain every column in ``variables``.
    variables : list of str
        Columns to correlate.

    Returns
    -------
    tuple of pandas.DataFrame
        ``(coefficients, p_values)``, both indexed by ``variables`` on both
        axes.

    Raises
    ------
    ValueError
        If a column is missing or has a non-finite value.
    """
    values = rows[variables].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite value in {variables}.")
    result = spearmanr(values, axis=0)
    coefficients = pd.DataFrame(result.statistic, index=variables, columns=variables)
    p_values = pd.DataFrame(result.pvalue, index=variables, columns=variables)
    return coefficients, p_values


def all_correlations(table: pd.DataFrame) -> pd.DataFrame:
    """Long table of the matrices of every family and quantum model."""
    quantum = table[table["circuit"].notna()].copy()
    quantum["score"] = quantum["primary"]
    records = []
    for (family, kernel, method), rows in quantum.groupby(
        ["family", "kernel", "method"]
    ):
        # Photonic rows carry a photon number; a photonic PQK pools its four
        # measurements (C1, C12, N1, N12) as a family pools its circuits.
        with_photons = "num_photons" in rows and rows["num_photons"].notna().all()
        variables = model_variables(kernel, method, with_photons)
        coefficients, p_values = correlation_matrices(rows, variables)
        for i, row_variable in enumerate(variables):
            for column_variable in variables[:i]:
                records.append(
                    {
                        "family": family,
                        "kernel": kernel,
                        "method": method,
                        "task": rows["task"].iloc[0],
                        "row": row_variable,
                        "column": column_variable,
                        "spearman_rho": coefficients.loc[row_variable, column_variable],
                        "p_value": p_values.loc[row_variable, column_variable],
                        "n_studies": len(rows),
                    }
                )
    return pd.DataFrame(records)


def _label(variable: str, task: str) -> str:
    if variable == "score":
        return "ROC-AUC" if task == "classification" else "MSE"
    return VARIABLE_LABELS[variable]


def _format_p(p_value: float) -> str:
    # scipy returns exactly 0 when the p-value underflows double precision.
    if p_value == 0:
        return "<1e-300"
    return f"{p_value:.0e}" if p_value < 0.01 else f"{p_value:.2g}"


def _draw_matrix(axis, records: pd.DataFrame, kernel: str, method: str) -> None:
    """Lower triangle: coefficients (colour and text); upper: p-values."""
    with_photons = "num_photons" in set(records["row"]) | set(records["column"])
    variables = model_variables(kernel, method, with_photons)
    task = records["task"].iloc[0]
    size = len(variables)
    # Eight-variable photonic matrices (with n_photons) need smaller text so
    # three-digit exponents such as 1e-148 do not run into the next cell.
    coefficient_fontsize, p_value_fontsize = (7.5, 7) if size < 8 else (6.5, 5.8)
    lookup = {(r.row, r.column): r for r in records.itertuples()}
    colour_grid = np.full((size, size), np.nan)
    for i in range(size):
        for j in range(i):
            colour_grid[i, j] = lookup[(variables[i], variables[j])].spearman_rho
    axis.imshow(colour_grid, cmap=DIVERGING, vmin=-1, vmax=1)
    for i in range(size):
        for j in range(size):
            if j < i:
                rho = colour_grid[i, j]
                axis.text(
                    j,
                    i,
                    f"{rho:.2f}",
                    ha="center",
                    va="center",
                    fontsize=coefficient_fontsize,
                    color=INK,
                )
            elif j > i:
                record = lookup[(variables[j], variables[i])]
                significant = record.p_value <= SIGNIFICANCE_LEVEL
                if significant:
                    axis.add_patch(
                        plt.Rectangle(
                            (j - 0.5, i - 0.5),
                            1,
                            1,
                            facecolor=SIGNIFICANT_FILL,
                            edgecolor="none",
                        )
                    )
                axis.text(
                    j,
                    i,
                    _format_p(record.p_value),
                    ha="center",
                    va="center",
                    fontsize=p_value_fontsize,
                    color=INK if significant else MUTED_INK,
                    fontweight="bold" if significant else "normal",
                )
    labels = [_label(v, task) for v in variables]
    axis.set_xticks(range(size))
    axis.set_yticks(range(size))
    axis.set_xticklabels(labels, fontsize=8, color=MUTED_INK, rotation=30, ha="right")
    axis.set_yticklabels(labels, fontsize=8, color=MUTED_INK)
    axis.set_xlim(-0.5, size - 0.5)
    axis.set_ylim(size - 0.5, -0.5)
    for boundary in range(size + 1):
        axis.axhline(boundary - 0.5, color=GRID, linewidth=0.6)
        axis.axvline(boundary - 0.5, color=GRID, linewidth=0.6)
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.tick_params(length=0)
    axis.set_title(f"Q{method}-{kernel}", fontsize=10, color=INK)


def _add_colourbar(figure, axes) -> None:
    mappable = plt.cm.ScalarMappable(cmap=DIVERGING, norm=plt.Normalize(-1, 1))
    bar = figure.colorbar(mappable, ax=axes, fraction=0.025, pad=0.02)
    bar.set_label("Spearman ρ (lower triangle)", fontsize=8, color=MUTED_INK)
    bar.ax.tick_params(labelsize=7, colors=MUTED_INK)


def figure_panels(
    correlations: pd.DataFrame, panel_rows: tuple[tuple[str, ...], ...]
) -> list[list[tuple[str, str, str]]]:
    """Lay out the matrices of a figure row by row.

    Parameters
    ----------
    correlations : pandas.DataFrame
        Output of :func:`all_correlations`.
    panel_rows : tuple of tuple of str
        Families of each figure row, in order. A row holds every quantum model
        of its families, family by family, in ``MODEL_ORDER``.

    Returns
    -------
    list of list of tuple
        ``(family, kernel, method)`` of each panel, one list per figure row.
    """
    layout = []
    for families in panel_rows:
        row_panels = []
        for family in families:
            subset = correlations[correlations["family"] == family]
            present = set(zip(subset["kernel"], subset["method"]))
            row_panels.extend(
                (family, kernel, method)
                for kernel, method in MODEL_ORDER
                if (kernel, method) in present
            )
        layout.append(row_panels)
    return layout


def plot_family_grid(
    correlations: pd.DataFrame,
    panel_rows: tuple[tuple[str, ...], ...],
    scope: str,
    title: str,
    path: Path,
) -> None:
    """Draw one matrix per family and quantum model, in the paper's rows."""
    layout = figure_panels(correlations, panel_rows)
    columns = max(len(row_panels) for row_panels in layout)
    # Photonic matrices have one variable more (n_photons); widen the cells
    # in proportion so the p-value text keeps fitting.
    variable_count = len(set(correlations["row"]) | set(correlations["column"]))
    scale = 1.3 if variable_count >= 8 else 1.0
    figure, axes = plt.subplots(
        len(layout),
        columns,
        figsize=(4.3 * scale * columns, 3.9 * scale * len(layout)),
        squeeze=False,
        gridspec_kw={"wspace": 0.42, "hspace": 0.38},
    )
    for row_axes, row_panels in zip(axes, layout):
        for axis in row_axes[len(row_panels) :]:
            axis.set_visible(False)
        for axis, (family, kernel, method) in zip(row_axes, row_panels):
            records = correlations[
                (correlations["family"] == family)
                & (correlations["kernel"] == kernel)
                & (correlations["method"] == method)
            ]
            _draw_matrix(axis, records, kernel, method)
            axis.set_title(
                f"{FAMILY_TITLES[family]}: Q{method}-{kernel} (n={records['n_studies'].iloc[0]})",
                fontsize=9.5,
                color=INK,
            )
    _add_colourbar(figure, axes)
    figure.suptitle(
        f"{title}\nUpper triangle: p-values; bold on green: p <= {SIGNIFICANCE_LEVEL}. "
        f"Scope: {scope}",
        fontsize=10,
        color=INK,
    )
    figure.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(figure)


def compare_with_paper(correlations: pd.DataFrame) -> pd.DataFrame:
    """Our QFMNIST coefficients next to paper Fig. 7."""
    ours = correlations[correlations["family"] == "qfmnist"].set_index(
        ["kernel", "method", "row", "column"]
    )
    records = []
    for (kernel, method), pairs in PAPER_FIG7.items():
        for (row_variable, column_variable), (paper_rho, paper_p) in pairs.items():
            record = ours.loc[(kernel, method, row_variable, column_variable)]
            records.append(
                {
                    "model": f"Q{method}-{kernel}",
                    "pair": f"{_label(row_variable, 'regression')} vs "
                    f"{_label(column_variable, 'regression')}",
                    "paper_rho": paper_rho,
                    "paper_p": paper_p,
                    "ours_rho": round(float(record["spearman_rho"]), 3),
                    "ours_p": float(f"{record['p_value']:.2g}"),
                    "same_sign": np.sign(paper_rho) == np.sign(record["spearman_rho"]),
                    "both_significant_or_not": (paper_p <= SIGNIFICANCE_LEVEL)
                    == (record["p_value"] <= SIGNIFICANCE_LEVEL),
                }
            )
    return pd.DataFrame(records)


def main(argv: list[str] | None = None) -> None:
    """Write the correlation table, the two figures and the paper comparison."""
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
    parser.add_argument(
        "--title-prefix",
        default="",
        help="Text put before the figure titles, e.g. 'MerLin photonic: '",
    )
    parser.add_argument(
        "--skip-paper-comparison",
        action="store_true",
        help="Do not write <label>_fig7_vs_paper.csv (for grids the paper did not run)",
    )
    args = parser.parse_args(argv)

    table = load_sweeps(args.sweep_dir, load_config_with_defaults(args.config))
    correlations = all_correlations(table)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    correlations.to_csv(args.out_dir / f"{args.label}_correlations.csv", index=False)
    plot_family_grid(
        correlations,
        FIG7_ROWS,
        args.scope,
        f"{args.title_prefix}Spearman correlations between hyperparameters and test "
        "MSE, QFMNIST family (paper Fig. 7)",
        args.out_dir / f"{args.label}_fig7_correlations_qfmnist.png",
    )
    plot_family_grid(
        correlations,
        G11_ROWS,
        args.scope,
        f"{args.title_prefix}Spearman correlations between hyperparameters and test "
        "score, other families (paper Fig. G11)",
        args.out_dir / f"{args.label}_figG11_correlations.png",
    )
    if args.skip_paper_comparison:
        return
    comparison = compare_with_paper(correlations)
    comparison.to_csv(args.out_dir / f"{args.label}_fig7_vs_paper.csv", index=False)
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
