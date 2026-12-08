"""PQK design analysis of the E6 sweep (paper Table 1, Table G1, Figs. G19-G22, 9).

Table 1: per dataset, the Spearman semi-partial correlation between each
choice of outer kernel kappa or measurement operator O_k (as a 0/1 indicator)
and the test score, with the effect of the other hyperparameters (n_layers,
C, epsilon for SVR, w_e) removed from the test score only (pingouin
``partial_corr(..., y_covar=...)``, paper Appendix B). The paper does not name
the covariates or the side they are removed from; this reading follows its
wording "while controlling for the effect of all other hyperparameters on the
test performance".

Table G1: per outer kernel and dataset, the semi-partial correlation of every
pair of hyperparameters (and the test score), each pair controlled for the
remaining ones on the second variable's side; rows with p <= 0.05 are kept.

Figs. G19 / G20: test score per measurement operator and outer kernel over
all circuits and layer counts.

Figs. 9 / G21 / G22 (QFMNIST d=8): distance d(G|G') of Eq. (15) between the
training Gram matrices of all models of one outer kernel (ordered by
operator, circuit, layer count), with var(F) of Eq. (16) (Gaussian) or
var(G) on top, w_e on the left, the outer-kernel parameters below and the
test MSE on the right.

The photonic counterpart (MerLin adaptation, ``photonic_pqk_design_merlin.json``) is
detected from the circuit names: its operators are the threshold and PNR
measurements C1, C2, C12, N1, N2, N12, its encodings are interferometer x
photon number, and the photon number joins the covariates of Table 1 and
Table G1. The paper has no values for it.

Example::

    python papers/quantum_kernel_benchmark/utils/analyze_pqk_design.py \\
        --config configs/pqk_design_original.json \\
        --sweep-dir papers/quantum_kernel_benchmark/outdir/<sweep> [...] \\
        --out-dir papers/quantum_kernel_benchmark/results \\
        --label pqk_design_offset0 --scope "..."
"""

from __future__ import annotations

import argparse
import itertools
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pingouin  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parents[1]
for path in (REPO_ROOT, PROJECT_DIR, PROJECT_DIR / "utils"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from lib.circuits import CIRCUIT_NAMES  # noqa: E402
from lib.photonic_kernels import PHOTONIC_ARCHITECTURES  # noqa: E402
from plot_performance import GRID, INK, MUTED_INK  # noqa: E402
from summarize_performance import load_config_with_defaults, load_sweeps  # noqa: E402

SIGNIFICANCE_LEVEL = 0.05
OUTER_KERNELS = ("gaussian", "matern", "rationalquadratic")
OUTER_KERNEL_LABELS = {
    "gaussian": "Gaussian",
    "matern": "Matérn 3/2",
    "rationalquadratic": "RationalQuadratic",
}
# Paper order of the measurement operators (Eqs. 10, 12, 14) and their labels.
MEASUREMENTS = ("X1", "Z1", "XZ1", "XYZ1", "X2", "Z2", "XZ2", "XYZ2", "XYZ12")
MEASUREMENT_LABELS = {
    "X1": "X k=1",
    "Z1": "Z k=1",
    "XZ1": "X+Z k=1",
    "XYZ1": "ΣP k=1",
    "X2": "X k=2",
    "Z2": "Z k=2",
    "XZ2": "X+Z k=2",
    "XYZ2": "ΣP k=2",
    "XYZ12": "P 1+2",
}
OUTER_PARAMETERS = {
    "gaussian": ("param_outer_gamma",),
    "matern": ("param_outer_length_scale",),
    "rationalquadratic": ("param_outer_length_scale", "param_outer_alpha"),
}
PARAMETER_LABELS = {
    "num_layers": "n_layers",
    "num_photons": "n_photons",
    "param_C": "C",
    "param_epsilon": "ε",
    "param_outer_gamma": "γ",
    "param_outer_length_scale": "ℓ",
    "param_outer_alpha": "α",
    "feature_width": "w_e",
    "score": "score",
}
# Paper Table 1 (Spearman rho of the semi-partial correlation), read from the
# PDF text layer; columns: the three outer kernels, then MEASUREMENTS.
PAPER_TABLE1 = {
    "friedman_d10": [
        -0.063,
        0.126,
        -0.068,
        0.237,
        0.183,
        -0.031,
        -0.220,
        0.187,
        0.087,
        0.012,
        -0.102,
        -0.352,
    ],
    "qfmnist_d8": [
        0.129,
        -0.09,
        0.045,
        0.129,
        0.107,
        -0.086,
        -0.097,
        0.113,
        0.057,
        -0.040,
        -0.051,
        -0.139,
    ],
    "nh3_pes_g32n-1M": [
        -0.265,
        0.261,
        -0.036,
        0.245,
        0.049,
        -0.040,
        -0.084,
        0.106,
        -0.022,
        0.056,
        -0.125,
        -0.203,
    ],
    "two_curves_diff_D13": [
        -0.297,
        0.394,
        -0.115,
        -0.340,
        -0.125,
        0.038,
        0.191,
        -0.265,
        0.020,
        0.012,
        0.210,
        0.256,
    ],
    "hidden_manifold_diff_m13": [
        0.188,
        0.038,
        -0.215,
        -0.149,
        -0.020,
        -0.007,
        -0.077,
        -0.086,
        0.036,
        0.025,
        0.166,
        0.113,
    ],
}
DATASET_TITLES = {
    "friedman_d10": "Friedman d=10",
    "qfmnist_d8": "QFMNIST d=8",
    "nh3_pes_g32n-1M": "NH3-PES",
    "two_curves_diff_D13": "two curves diff D=13",
    "hidden_manifold_diff_m13": "hidden manifold diff m=13",
}
KERNEL_COLORS = {
    "gaussian": "#2a78d6",
    "matern": "#0f7a55",
    "rationalquadratic": "#eb6834",
}
GRAM_DATASET = "qfmnist_d8"
# Photonic operators: threshold clicks (C) or photon numbers (N), one-body (1),
# two-mode (2) or both (12); the counterparts of the paper's k = 1, 2, 1 + 2.
PHOTONIC_DESIGN_MEASUREMENTS = ("C1", "C2", "C12", "N1", "N2", "N12")
PHOTONIC_MEASUREMENT_LABELS = {
    "C1": "click k=1",
    "C2": "click k=2",
    "C12": "click 1+2",
    "N1": "n k=1",
    "N2": "n k=2",
    "N12": "n 1+2",
}


@dataclass(frozen=True)
class DesignFamily:
    """Operators, model order and covariates of one PQK design sweep.

    Attributes
    ----------
    photonic : bool
        True for the MerLin adaptation, False for the gate-based E6.
    measurements : tuple of str
        Operators in figure order.
    measurement_labels : dict
        Axis label of each operator.
    extra_covariates : tuple of str
        Covariates besides those of :func:`shared_covariates`.
    box_caption : str
        What one box of Figs. G19 / G20 pools.
    order_caption : str
        Model order of Figs. 9 / G21 / G22.
    paper_table1 : dict or None
        Paper Table 1 values, or None when the paper has none.
    """

    photonic: bool
    measurements: tuple
    measurement_labels: dict
    extra_covariates: tuple
    box_caption: str
    order_caption: str
    paper_table1: dict | None


GATE_DESIGN = DesignFamily(
    photonic=False,
    measurements=MEASUREMENTS,
    measurement_labels=MEASUREMENT_LABELS,
    extra_covariates=(),
    box_caption="9 circuits x 8 layer counts per box",
    order_caption="operator, then circuit (paper order), then n_layers 1-8",
    paper_table1=PAPER_TABLE1,
)
PHOTONIC_DESIGN = DesignFamily(
    photonic=True,
    measurements=PHOTONIC_DESIGN_MEASUREMENTS,
    measurement_labels=PHOTONIC_MEASUREMENT_LABELS,
    extra_covariates=("num_photons",),
    box_caption="2 architectures x 4 photon numbers x 8 layer counts per box",
    order_caption=(
        "operator, then architecture (Mesh, BeamSplitter), photon number 2-5, "
        "n_layers 1-8"
    ),
    paper_table1=None,
)


def design_for(rows: pd.DataFrame) -> DesignFamily:
    """Return the design family of the rows (gate-based or photonic).

    Raises
    ------
    ValueError
        If the rows mix gate-based and photonic circuits.
    """
    photonic = rows["circuit"].isin(PHOTONIC_ARCHITECTURES)
    if photonic.all():
        return PHOTONIC_DESIGN
    if not photonic.any():
        return GATE_DESIGN
    raise ValueError("The rows mix gate-based and photonic circuits.")


def design_rows(table: pd.DataFrame) -> pd.DataFrame:
    """Quantum rows of the E6 sweep with the test score as ``score``."""
    rows = table[table["circuit"].notna()].copy()
    rows["score"] = rows["primary"]
    unknown = set(rows["measurement"]) - set(design_for(rows).measurements)
    if unknown:
        raise ValueError(f"Unknown measurement operators {sorted(unknown)}.")
    return rows


def shared_covariates(task: str, design: DesignFamily = GATE_DESIGN) -> list[str]:
    """Hyperparameters that every E6 model of a task has (Table 1 covariates)."""
    covariates = ["num_layers", "param_C", "feature_width"]
    if task == "regression":
        covariates.append("param_epsilon")
    return covariates + list(design.extra_covariates)


def table1(rows: pd.DataFrame) -> pd.DataFrame:
    """Semi-partial Spearman correlation of each kappa / O_k choice with the score.

    Parameters
    ----------
    rows : pandas.DataFrame
        Output of :func:`design_rows`.

    Returns
    -------
    pandas.DataFrame
        One row per dataset and choice: ``rho``, ``p_value``, ``n`` and the
        paper value (None for the photonic sweep).
    """
    design = design_for(rows)
    records = []
    for dataset, subset in rows.groupby("dataset"):
        covariates = shared_covariates(subset["task"].iloc[0], design)
        choices = [("outer_kernel", k) for k in OUTER_KERNELS] + [
            ("measurement", m) for m in design.measurements
        ]
        for column_index, (column, value) in enumerate(choices):
            data = subset[covariates + ["score"]].astype(float).copy()
            data["indicator"] = (subset[column] == value).astype(float)
            result = pingouin.partial_corr(
                data=data,
                x="indicator",
                y="score",
                y_covar=covariates,
                method="spearman",
            )
            paper = (design.paper_table1 or {}).get(dataset)
            records.append(
                {
                    "dataset": dataset,
                    "choice_type": column,
                    "choice": value,
                    "rho": float(result["r"].iloc[0]),
                    "p_value": float(
                        result["p_val"].iloc[0]
                        if "p_val" in result
                        else result["p-val"].iloc[0]
                    ),
                    "n": int(result["n"].iloc[0]),
                    "paper_rho": None if paper is None else paper[column_index],
                }
            )
    return pd.DataFrame(records)


def table_g1(rows: pd.DataFrame) -> pd.DataFrame:
    """Pairwise semi-partial Spearman correlations per outer kernel and dataset."""
    design = design_for(rows)
    records = []
    for (dataset, outer_kernel), subset in rows.groupby(["dataset", "outer_kernel"]):
        task = subset["task"].iloc[0]
        variables = (
            ["num_layers", "param_C"]
            + list(design.extra_covariates)
            + (["param_epsilon"] if task == "regression" else [])
            + list(OUTER_PARAMETERS[outer_kernel])
            + ["feature_width", "score"]
        )
        data = subset[variables].astype(float)
        for x, y in itertools.combinations(variables, 2):
            covariates = [v for v in variables if v not in (x, y)]
            result = pingouin.partial_corr(
                data=data, x=x, y=y, y_covar=covariates, method="spearman"
            )
            p_column = "p_val" if "p_val" in result else "p-val"
            records.append(
                {
                    "dataset": dataset,
                    "outer_kernel": outer_kernel,
                    "x": PARAMETER_LABELS[x],
                    "y": PARAMETER_LABELS[y]
                    if y != "score"
                    else ("MSE" if task == "regression" else "ROC-AUC"),
                    "rho": float(result["r"].iloc[0]),
                    "p_value": float(result[p_column].iloc[0]),
                    "n": int(result["n"].iloc[0]),
                }
            )
    table = pd.DataFrame(records)
    table["significant"] = table["p_value"] <= SIGNIFICANCE_LEVEL
    return table


def plot_scores_per_operator(
    rows: pd.DataFrame, datasets: list[str], title: str, scope: str, path: Path
) -> None:
    """Paper Figs. G19 / G20: score per operator and outer kernel."""
    design = design_for(rows)
    measurements = design.measurements
    figure, axes = plt.subplots(
        len(datasets), 1, figsize=(12, 3.6 * len(datasets)), squeeze=False
    )
    width = 0.8 / len(OUTER_KERNELS)
    for axis, dataset in zip(axes[:, 0], datasets):
        subset = rows[rows["dataset"] == dataset]
        for position, outer_kernel in enumerate(OUTER_KERNELS):
            data = [
                subset[
                    (subset["outer_kernel"] == outer_kernel)
                    & (subset["measurement"] == m)
                ]["score"].to_numpy()
                for m in measurements
            ]
            offsets = [i + (position - 1) * width for i in range(len(measurements))]
            color = KERNEL_COLORS[outer_kernel]
            axis.boxplot(
                data,
                positions=offsets,
                widths=width * 0.82,
                patch_artist=True,
                manage_ticks=False,
                boxprops={"facecolor": color, "edgecolor": color, "linewidth": 0.8},
                whiskerprops={"color": MUTED_INK, "linewidth": 0.8},
                capprops={"color": MUTED_INK, "linewidth": 0.8},
                medianprops={"color": "#fcfcfb", "linewidth": 1.2},
                flierprops={
                    "marker": "o",
                    "markersize": 2.5,
                    "markerfacecolor": "#a9a8a3",
                    "markeredgecolor": "none",
                },
            )
            axis.plot(
                [],
                [],
                color=color,
                linewidth=7,
                solid_capstyle="butt",
                label=OUTER_KERNEL_LABELS[outer_kernel],
            )
        for boundary in range(len(measurements) - 1):
            axis.axvline(boundary + 0.5, color=GRID, linewidth=0.7, zorder=0)
        task = subset["task"].iloc[0]
        if task == "regression":
            axis.set_yscale("log")
        axis.set_xlim(-0.5, len(measurements) - 0.5)
        axis.set_xticks(range(len(measurements)))
        axis.set_xticklabels([design.measurement_labels[m] for m in measurements])
        axis.set_ylabel(
            "test ROC-AUC" if task == "classification" else "test MSE", color=MUTED_INK
        )
        axis.set_title(
            f"{DATASET_TITLES.get(dataset, dataset)} ({design.box_caption})",
            fontsize=10,
            color=INK,
        )
        axis.tick_params(colors=MUTED_INK, labelsize=8)
        for spine in axis.spines.values():
            spine.set_color(GRID)
        axis.legend(
            loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False
        )
    figure.suptitle(f"{title}\nScope: {scope}", fontsize=10, color=INK)
    figure.tight_layout()
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)


def gram_distance_matrix(grams: np.ndarray) -> np.ndarray:
    """d(G|G') of paper Eq. (15) for every pair of Gram matrices.

    Parameters
    ----------
    grams : numpy.ndarray
        Shape ``(n_models, n_train, n_train)``.

    Returns
    -------
    numpy.ndarray
        Shape ``(n_models, n_models)``: mean squared entry difference.
    """
    flat = grams.reshape(grams.shape[0], -1)
    squared_norms = np.einsum("ij,ij->i", flat, flat)
    distances = (
        squared_norms[:, None] + squared_norms[None, :] - 2 * flat @ flat.T
    ) / flat.shape[1]
    return np.clip(distances, 0.0, None)


def projected_feature_matrix(gram: np.ndarray, gamma: float) -> np.ndarray:
    """F of paper Eq. (16) for a Gaussian outer kernel: -log(G) / gamma."""
    return -np.log(np.clip(gram, np.finfo(float).tiny, None)) / gamma


def load_grams(rows: pd.DataFrame, sweep_dirs: list[Path]) -> np.ndarray:
    """Gram matrices of ``rows`` (in row order) from ``gram/<index>.npz`` files."""
    paths = {}
    for sweep_dir in sweep_dirs:
        for path in sweep_dir.glob("**/gram/*.npz"):
            paths[int(path.stem)] = path
    missing = [int(i) for i in rows["study_index"] if int(i) not in paths]
    if missing:
        raise ValueError(
            f"{len(missing)} Gram matrices missing, e.g. study {missing[:3]}."
        )
    return np.stack([np.load(paths[int(i)])["gram_train"] for i in rows["study_index"]])


def plot_gram_analysis(
    rows: pd.DataFrame,
    grams: np.ndarray,
    outer_kernel: str,
    title: str,
    scope: str,
    path: Path,
) -> None:
    """Paper Fig. 9 / G21 / G22 for one outer kernel."""
    design = design_for(rows)
    measurements = design.measurements
    labels = design.measurement_labels
    distances = gram_distance_matrix(grams)
    if outer_kernel == "gaussian":
        spread = np.array(
            [
                projected_feature_matrix(g, gamma).var()
                for g, gamma in zip(grams, rows["param_outer_gamma"])
            ]
        )
        spread_label = "var(F)"
    else:
        spread = grams.reshape(grams.shape[0], -1).var(axis=1)
        spread_label = "var(G)"
    parameters = OUTER_PARAMETERS[outer_kernel]
    count = len(rows)
    figure = plt.figure(figsize=(15, 11 + 0.9 * (len(parameters) - 1)))
    grid = GridSpec(
        2 + len(parameters),
        4,
        figure=figure,
        width_ratios=[1.1, 6, 1.3, 2.4],
        height_ratios=[1.1, 6] + [1.0] * len(parameters),
        wspace=0.08,
        hspace=0.08,
    )
    heat = figure.add_subplot(grid[1, 1])
    image = heat.imshow(
        distances,
        cmap="magma_r",
        vmin=0,
        vmax=1,
        aspect="auto",
        interpolation="nearest",
    )
    section = count // len(measurements)
    ticks = [section * (i + 0.5) for i in range(len(measurements))]
    for boundary in range(1, len(measurements)):
        heat.axhline(boundary * section - 0.5, color="white", linewidth=0.6)
        heat.axvline(boundary * section - 0.5, color="white", linewidth=0.6)
    top = figure.add_subplot(grid[0, 1], sharex=heat)
    top.semilogy(np.arange(count), spread, ".", markersize=2, color=INK)
    top.yaxis.set_minor_formatter(NullFormatter())
    top.set_ylabel(spread_label, fontsize=8, color=MUTED_INK)
    top.tick_params(labelbottom=False, labelsize=7)
    left = figure.add_subplot(grid[1, 0], sharey=heat)
    left.plot(
        rows["feature_width"].to_numpy(), np.arange(count), ".", markersize=2, color=INK
    )
    left.set_xlabel("w_e", fontsize=8, color=MUTED_INK)
    left.set_yticks(ticks)
    left.set_yticklabels([labels[m] for m in measurements], fontsize=7)
    right = figure.add_subplot(grid[1, 2], sharey=heat)
    right.semilogx(
        rows["score"].to_numpy(), np.arange(count), ".", markersize=2, color=INK
    )
    right.xaxis.set_minor_formatter(NullFormatter())
    right.set_xlabel("test MSE", fontsize=8, color=MUTED_INK)
    right.tick_params(labelleft=False, labelsize=7)
    for offset, parameter in enumerate(parameters):
        bottom = figure.add_subplot(grid[2 + offset, 1], sharex=heat)
        bottom.semilogy(
            np.arange(count), rows[parameter].to_numpy(), ".", markersize=2, color=INK
        )
        bottom.yaxis.set_minor_formatter(NullFormatter())
        bottom.set_ylabel(PARAMETER_LABELS[parameter], fontsize=8, color=MUTED_INK)
        bottom.tick_params(labelsize=7, labelbottom=offset == len(parameters) - 1)
        if offset == len(parameters) - 1:
            bottom.set_xticks(ticks)
            bottom.set_xticklabels(
                [labels[m] for m in measurements],
                fontsize=7,
                rotation=30,
                ha="right",
            )
    # Zoom-ins: the best-spread model and the most ill-conditioned one.
    for row_offset, (index, label) in enumerate(
        ((int(np.argmax(spread)), "largest"), (int(np.argmin(spread)), "smallest"))
    ):
        zoom = figure.add_subplot(
            grid[row_offset, 3] if row_offset == 0 else grid[1, 3]
        )
        matrix = (
            projected_feature_matrix(
                grams[index], rows["param_outer_gamma"].iloc[index]
            )
            if outer_kernel == "gaussian"
            else grams[index]
        )
        zoom.imshow(matrix, cmap="viridis", interpolation="nearest")
        model = rows.iloc[index]
        photons = f", n={int(model['num_photons'])}" if design.photonic else ""
        zoom.set_title(
            f"{'F' if outer_kernel == 'gaussian' else 'G'}, {label} {spread_label}\n"
            f"{labels[model['measurement']]}, {model['circuit']}{photons}, "
            f"L={int(model['num_layers'])}",
            fontsize=7.5,
            color=INK,
        )
        zoom.set_xticks([])
        zoom.set_yticks([])
    # Shared axes copy tick labels into the heatmap; keep it label-free.
    heat.tick_params(labelleft=False, labelbottom=False, length=0)
    bar_cell = figure.add_subplot(grid[2, 3])
    bar_cell.axis("off")
    bar_axis = bar_cell.inset_axes([0.08, 0.55, 0.84, 0.22])
    bar = figure.colorbar(image, cax=bar_axis, orientation="horizontal")
    bar.set_label("d(G|G') (Eq. 15)", fontsize=8, color=MUTED_INK)
    bar.ax.tick_params(labelsize=7)
    figure.suptitle(
        f"{title}; models ordered by {design.order_caption}\nScope: {scope}",
        fontsize=10,
        color=INK,
    )
    figure.savefig(path, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(figure)


def ordered_gram_rows(rows: pd.DataFrame, outer_kernel: str) -> pd.DataFrame:
    """QFMNIST d=8 rows of one outer kernel in the paper's model order."""
    design = design_for(rows)
    subset = rows[
        (rows["dataset"] == GRAM_DATASET) & (rows["outer_kernel"] == outer_kernel)
    ].copy()
    subset["measurement_order"] = subset["measurement"].map(design.measurements.index)
    if design.photonic:
        subset["circuit_order"] = subset["circuit"].map(PHOTONIC_ARCHITECTURES.index)
        keys = ["measurement_order", "circuit_order", "num_photons", "num_layers"]
    else:
        subset["circuit_order"] = subset["circuit"].map(CIRCUIT_NAMES.index)
        keys = ["measurement_order", "circuit_order", "num_layers"]
    return subset.sort_values(keys, ignore_index=True)


def main(argv: list[str] | None = None) -> None:
    """Write Table 1, Table G1, Figs. G19, G20, 9, G21 and G22."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--config", required=True, help="Sweep config relative to the paper folder"
    )
    parser.add_argument("--sweep-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--scope", required=True)
    parser.add_argument(
        "--title-prefix",
        default="",
        help="Text put before the figure titles, e.g. 'MerLin photonic: '",
    )
    args = parser.parse_args(argv)

    rows = design_rows(
        load_sweeps(args.sweep_dir, load_config_with_defaults(args.config))
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    first_table = table1(rows)
    first_table.to_csv(args.out_dir / f"{args.label}_table1.csv", index=False)
    second_table = table_g1(rows)
    second_table.to_csv(
        args.out_dir / f"{args.label}_tableG1_all_pairs.csv", index=False
    )
    regression = [
        d
        for d in PAPER_TABLE1
        if d in set(rows["dataset"])
        and rows[rows["dataset"] == d]["task"].iloc[0] == "regression"
    ]
    classification = [
        d for d in PAPER_TABLE1 if d in set(rows["dataset"]) and d not in regression
    ]
    plot_scores_per_operator(
        rows,
        regression,
        f"{args.title_prefix}QSVR-PQK test MSE per measurement operator and outer "
        "kernel (paper Fig. G19)",
        args.scope,
        args.out_dir / f"{args.label}_figG19_regression.png",
    )
    plot_scores_per_operator(
        rows,
        classification,
        f"{args.title_prefix}QSVC-PQK test ROC-AUC per measurement operator and "
        "outer kernel (paper Fig. G20)",
        args.scope,
        args.out_dir / f"{args.label}_figG20_classification.png",
    )
    for outer_kernel, figure_name in (
        ("gaussian", "fig9"),
        ("matern", "figG21"),
        ("rationalquadratic", "figG22"),
    ):
        ordered = ordered_gram_rows(rows, outer_kernel)
        plot_gram_analysis(
            ordered,
            load_grams(ordered, args.sweep_dir),
            outer_kernel,
            f"{args.title_prefix}QFMNIST d=8, {OUTER_KERNEL_LABELS[outer_kernel]} "
            f"outer kernel (paper {figure_name.replace('fig', 'Fig. ')})",
            args.scope,
            args.out_dir / f"{args.label}_{figure_name}_gram_qfmnist_d8.png",
        )
    pd.set_option("display.width", 200)
    print(first_table.round(3).to_string(index=False))
    print(second_table[second_table["significant"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
