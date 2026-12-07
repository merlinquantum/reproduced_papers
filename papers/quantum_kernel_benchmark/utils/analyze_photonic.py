"""Post-hoc analyses of the full photonic grid next to the gate-based grid.

Uses finished study rows only (no new simulation). Each analysis is done the
same way for the MerLin photonic grid and the gate-based grid, so
the two can be read side by side:

1. ``score_correlations``: Spearman correlation of the test error (MSE, or
   1 - ROC-AUC) with each hyperparameter, per family, method and kernel
   family (photonic counterpart of paper Figs. 7 / G11). The error is used
   instead of the score so that a positive coefficient always means "larger
   value, worse model".
2. ``gram_concentration``: off-diagonal mean of the selected model's
   training Gram matrix against the size of the state space (Fock dimension
   ``C(m + n - 1, n)`` for ``n`` photons in ``m`` modes, ``2 ** q`` for
   ``q`` qubits), and the share and test error of flat (all entries near 1)
   and near-identity (off-diagonal entries near 0) Gram matrices.
3. ``overfitting``: training against test error per family and kernel
   family (photonic counterpart of paper Fig. G10).
4. ``encoding_summary``: median test error per encoding (photonic
   architecture and photon number, or gate circuit) over the layer counts
   of one dataset and over the datasets and layer counts of a family
   (photonic counterpart of paper Fig. 8), with the spread between the best
   and the worst encoding.

Writes ``<label>_<analysis>.csv`` files and figures to ``--out-dir``.

Example (paper folder)::

    python utils/analyze_photonic.py \\
        --photonic-config configs/photonic_grid_original_merlin.json \\
        --photonic-sweep-dir outdir/sweep_photonic_full_offset0_cluster ... \\
        --gate-sweep-dir outdir/sweep_original_offset0_attempt3 ... \\
        --out-dir results --label photonic_full_offset0
"""

from __future__ import annotations

import argparse
import sys
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parents[1]
for path in (REPO_ROOT, PROJECT_DIR, PROJECT_DIR / "utils"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from compare_photonic import (  # noqa: E402
    GATE_MEDIAN_COLOR,
    GRID,
    INK,
    MUTED_INK,
    PHOTONIC_STYLES,
)
from summarize_performance import load_config_with_defaults, load_sweeps  # noqa: E402

PHOTONIC_FQK_COLOR = PHOTONIC_STYLES["FQK"]["color"]
# Off-diagonal Gram mean above / below which a kernel counts as flat (every
# point looks the same) or near-identity (every point looks different).
FLAT_THRESHOLD = 1 - 1e-4
IDENTITY_THRESHOLD = 0.02
# Hyperparameters entering the correlation analysis; regularization is
# lambda (KRR) or C (SVR / SVC), num_photons exists for photonic rows only.
CORRELATION_VARIABLES = (
    "regularization",
    "param_epsilon",
    "param_outer_gamma",
    "feature_width",
    "num_layers",
    "num_photons",
)
# Training error below which a regression model counts as interpolating.
INTERPOLATION_MSE = 1e-10


def prepare(table: pd.DataFrame, modality: str) -> pd.DataFrame:
    """Add the columns shared by all analyses to the quantum study rows.

    Parameters
    ----------
    table : pandas.DataFrame
        Output of ``summarize_performance.load_sweeps``.
    modality : str
        ``"photonic"`` or ``"gate"``.

    Returns
    -------
    pandas.DataFrame
        Quantum rows only, with ``modality``, ``kernel_label`` (FQK, PQK or
        PQK-<measurement> for photonic rows), ``encoding`` (architecture and
        photon number, or circuit name), ``state_dimension``, ``error`` and
        ``train_error`` (MSE, or 1 - ROC-AUC) and ``regularization``.
    """
    rows = table[table["circuit"].notna()].copy()
    rows["modality"] = modality
    classification = rows["task"] == "classification"
    rows["error"] = np.where(classification, 1 - rows["primary"], rows["primary"])
    rows["train_error"] = np.where(
        classification, 1 - rows["primary_train"], rows["primary_train"]
    )
    rows["regularization"] = np.where(
        rows["method"] == "KRR", rows.get("param_alpha"), rows.get("param_C")
    )
    if modality == "photonic":
        rows["kernel_label"] = np.where(
            rows["kernel"] == "PQK", "PQK-" + rows["measurement"].astype(str), "FQK"
        )
        rows["encoding"] = (
            rows["circuit"] + "-n" + rows["num_photons"].astype(int).astype(str)
        )
        # num_qubits holds the mode count m = d + 1 for photonic rows.
        rows["state_dimension"] = [
            comb(int(m) + int(n) - 1, int(n))
            for m, n in zip(rows["num_qubits"], rows["num_photons"])
        ]
    else:
        rows["kernel_label"] = rows["kernel"]
        rows["encoding"] = rows["circuit"]
        rows["num_photons"] = np.nan
        rows["state_dimension"] = 2 ** rows["num_qubits"].astype(int)
    for column in CORRELATION_VARIABLES:
        if column not in rows:
            rows[column] = np.nan
    return rows


def score_correlations(rows: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation of the test error with every hyperparameter.

    One coefficient per modality, family, method, kernel family (FQK / PQK;
    photonic PQK pools its four measurements) and variable, over all studies
    (datasets, encodings, layer counts) of that group.
    """
    records = []
    for (modality, family, method, kernel), group in rows.groupby(
        ["modality", "family", "method", "kernel"]
    ):
        for variable in CORRELATION_VARIABLES:
            values = group[variable].astype(float)
            usable = values.notna() & group["error"].notna()
            if usable.sum() < 3 or values[usable].nunique() < 2:
                continue
            rho, p_value = spearmanr(values[usable], group.loc[usable, "error"])
            records.append(
                {
                    "modality": modality,
                    "family": family,
                    "method": method,
                    "kernel": kernel,
                    "variable": variable,
                    "rho": rho,
                    "p_value": p_value,
                    "n": int(usable.sum()),
                }
            )
    return pd.DataFrame(records)


def gram_classes(rows: pd.DataFrame) -> pd.Series:
    """Label each study's training Gram matrix flat, near-identity or normal."""
    mean = rows["gram_train_offdiag_mean"]
    return pd.Series(
        np.select(
            [mean > FLAT_THRESHOLD, mean < IDENTITY_THRESHOLD],
            ["flat", "near_identity"],
            default="normal",
        ),
        index=rows.index,
    )


def gram_concentration(rows: pd.DataFrame) -> pd.DataFrame:
    """Gram statistics per modality, family, kernel label and state dimension."""
    rows = rows.assign(gram_class=gram_classes(rows))
    records = []
    for keys, group in rows.groupby(
        ["modality", "family", "kernel_label", "state_dimension"]
    ):
        record = dict(
            zip(["modality", "family", "kernel_label", "state_dimension"], keys)
        )
        record.update(
            n=len(group),
            offdiag_mean_median=group["gram_train_offdiag_mean"].median(),
            feature_width_median=group["feature_width"].median(),
            flat_share=(group["gram_class"] == "flat").mean(),
            near_identity_share=(group["gram_class"] == "near_identity").mean(),
            error_median=group["error"].median(),
        )
        records.append(record)
    return pd.DataFrame(records)


def gram_class_effect(rows: pd.DataFrame) -> pd.DataFrame:
    """Test error of flat and near-identity Gram matrices relative to normal ones.

    Each study's error is divided by the median error of the normal-Gram
    studies of the same modality, dataset, method and kernel label, so that
    datasets of different difficulty can be pooled; the table reports the
    median of that ratio per class.
    """
    rows = rows.assign(gram_class=gram_classes(rows))
    group_keys = ["modality", "dataset", "method", "kernel_label"]
    normal_median = (
        rows[rows["gram_class"] == "normal"].groupby(group_keys)["error"].median()
    )
    reference = rows.join(normal_median.rename("normal_error"), on=group_keys)
    reference["error_ratio_to_normal"] = reference["error"] / reference[
        "normal_error"
    ].clip(lower=np.finfo(float).tiny)
    return (
        reference.groupby(["modality", "family", "kernel_label", "gram_class"])
        .agg(
            n=("error", "size"),
            error_ratio_to_normal_median=("error_ratio_to_normal", "median"),
            feature_width_median=("feature_width", "median"),
        )
        .reset_index()
    )


def concentration_trend(rows: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation of the state dimension with the Gram mean and w_e.

    Per modality, family and kernel label: does the kernel concentrate
    (off-diagonal mean falls) as the state space grows, and does the
    optimizer answer with a narrower feature range?
    """
    records = []
    for keys, group in rows.groupby(["modality", "family", "kernel_label"]):
        record = dict(zip(["modality", "family", "kernel_label"], keys))
        for column in ("gram_train_offdiag_mean", "feature_width"):
            rho, p_value = spearmanr(group["state_dimension"], group[column])
            record[f"rho_dimension_{column}"] = rho
            record[f"p_dimension_{column}"] = p_value
        record["n"] = len(group)
        records.append(record)
    return pd.DataFrame(records)


def overfitting(rows: pd.DataFrame) -> pd.DataFrame:
    """Training and test error per modality, family and kernel label."""
    records = []
    for keys, group in rows.groupby(["modality", "family", "task", "kernel_label"]):
        regression = keys[2] == "regression"
        interpolating = (
            group["train_error"] < INTERPOLATION_MSE
            if regression
            else group["train_error"] <= 0
        )
        records.append(
            {
                **dict(zip(["modality", "family", "task", "kernel_label"], keys)),
                "n": len(group),
                "train_error_median": group["train_error"].median(),
                "test_error_median": group["error"].median(),
                "interpolating_share": interpolating.mean(),
            }
        )
    return pd.DataFrame(records)


def encoding_summary(
    rows: pd.DataFrame, single_datasets: dict[str, str]
) -> pd.DataFrame:
    """Median test error per encoding, for one dataset and for a whole family.

    Parameters
    ----------
    rows : pandas.DataFrame
        Output of :func:`prepare` for one or both modalities.
    single_datasets : dict
        Family -> dataset used for the single-dataset view (as in paper
        Fig. 8).

    Returns
    -------
    pandas.DataFrame
        One row per modality, scope ("family" or the dataset name), family,
        method, kernel label and encoding, with the median error and its
        ratio to the best encoding of the same group.
    """
    records = []
    scopes = [("family", rows)] + [
        (dataset, rows[rows["dataset"] == dataset])
        for dataset in single_datasets.values()
    ]
    for scope, subset in scopes:
        keys = ["modality", "family", "method", "kernel_label", "encoding"]
        medians = subset.groupby(keys)["error"].median().reset_index()
        medians["scope"] = scope
        group_keys = ["modality", "family", "method", "kernel_label"]
        best = medians.groupby(group_keys)["error"].transform("min")
        medians["ratio_to_best_encoding"] = medians["error"] / best
        records.append(medians)
    return pd.concat(records, ignore_index=True)


def plot_fqk_concentration(rows: pd.DataFrame, path: Path) -> None:
    """FQK Gram statistics against the state-space size, gate vs photonic.

    Only Friedman and QFMNIST are drawn: they are the families whose
    gate-based state space grows (``2 ** d`` for d = 2..15), so both grids
    cover a range of dimensions. Points are medians over the studies whose
    state dimension rounds to the same power of two.
    """
    families = ("friedman", "qfmnist")
    styles = {
        "gate": {"color": GATE_MEDIAN_COLOR, "marker": "s", "label": "gate-based"},
        "photonic": {"color": PHOTONIC_FQK_COLOR, "marker": "o", "label": "photonic"},
    }
    fqk = rows[(rows["kernel_label"] == "FQK") & rows["family"].isin(families)].copy()
    fqk["log2_dimension"] = np.round(np.log2(fqk["state_dimension"])).astype(int)
    fqk["near_identity"] = gram_classes(fqk) == "near_identity"
    binned = (
        fqk.groupby(["modality", "family", "log2_dimension"])
        .agg(
            offdiag_mean=("gram_train_offdiag_mean", "median"),
            near_identity=("near_identity", "mean"),
            n=("error", "size"),
        )
        .reset_index()
    )
    figure, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, squeeze=False)
    metrics = (
        ("offdiag_mean", "median off-diagonal Gram entry"),
        ("near_identity", "share of near-identity Grams"),
    )
    for column_index, family in enumerate(families):
        for row_index, (metric, ylabel) in enumerate(metrics):
            axis = axes[row_index][column_index]
            for modality, style in styles.items():
                subset = binned[
                    (binned["modality"] == modality) & (binned["family"] == family)
                ].sort_values("log2_dimension")
                axis.plot(
                    2.0 ** subset["log2_dimension"],
                    subset[metric],
                    color=style["color"],
                    marker=style["marker"],
                    markersize=5,
                    linewidth=2,
                    label=style["label"],
                )
                if row_index == 1 and column_index == 1 and len(subset):
                    # Direct labels at the line ends (two series).
                    axis.annotate(
                        style["label"],
                        (
                            2.0 ** subset["log2_dimension"].iloc[-1],
                            subset[metric].iloc[-1],
                        ),
                        xytext=(-4, 8),
                        textcoords="offset points",
                        ha="right",
                        fontsize=8,
                        color=MUTED_INK,
                    )
            axis.set_xscale("log", base=2)
            axis.set_ylim(0, 1)
            axis.grid(True, color=GRID, linewidth=0.6)
            axis.set_axisbelow(True)
            for spine in axis.spines.values():
                spine.set_color(GRID)
            axis.tick_params(colors=MUTED_INK, labelsize=8)
            axis.set_ylabel(ylabel, fontsize=8, color=MUTED_INK)
            if row_index == 0:
                axis.set_title(f"{family}, FQK", fontsize=9, color=INK)
            else:
                axis.set_xlabel(
                    "state-space dimension (2^q qubit states; C(m+n-1, n) Fock states)",
                    fontsize=8,
                    color=MUTED_INK,
                )
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.legend(
        handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8
    )
    figure.suptitle(
        "FQK concentration of the tuned models: training Gram matrix against the "
        "size of the state space; one seed",
        fontsize=10,
        color=INK,
    )
    figure.tight_layout(rect=(0, 0.05, 1, 0.95))
    figure.savefig(path, dpi=150)
    plt.close(figure)


FIG8_DATASETS = {
    "friedman": "friedman_d15",
    "two_curves_diff": "two_curves_diff_D13",
    "qfmnist": "qfmnist_d15",
    "hidden_manifold_diff": "hidden_manifold_diff_m13",
}


def main(argv: list[str] | None = None) -> None:
    """Write the four analysis tables (and figures) for both grids."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--photonic-config", required=True)
    parser.add_argument("--photonic-sweep-dir", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--gate-config", default="configs/performance_grid_original.json"
    )
    parser.add_argument("--gate-sweep-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--label", required=True)
    args = parser.parse_args(argv)

    photonic = prepare(
        load_sweeps(
            args.photonic_sweep_dir, load_config_with_defaults(args.photonic_config)
        ),
        "photonic",
    )
    gate = prepare(
        load_sweeps(args.gate_sweep_dir, load_config_with_defaults(args.gate_config)),
        "gate",
    )
    rows = pd.concat([photonic, gate], ignore_index=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "score_correlations": score_correlations(rows),
        "gram_concentration": gram_concentration(rows),
        "gram_class_effect": gram_class_effect(rows),
        "concentration_trend": concentration_trend(rows),
        "overfitting": overfitting(rows),
        "encoding_summary": encoding_summary(rows, FIG8_DATASETS),
    }
    for name, table in outputs.items():
        table.to_csv(args.out_dir / f"{args.label}_{name}.csv", index=False)
        print(f"{name}: {len(table)} rows")
    plot_fqk_concentration(rows, args.out_dir / f"{args.label}_fqk_concentration.png")


if __name__ == "__main__":
    main()
