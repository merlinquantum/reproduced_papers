"""Compare the MerLin photonic adaptation with the gate-based grid.

Applies the comparison fixed before the photonic runs:

* photonic: per dataset, method, kernel (``FQK``, ``PQK-C1``, ``PQK-C12``,
  ``PQK-N1``, ``PQK-N12``), architecture and photon number, the layer count
  with the best test score (paper Fig. 4 rule; the CV rule is reported too).
  The photonic encodings (architecture x photon number) play the role of the
  nine gate-based circuits;
* gate-based (``performance_grid_original.json``, same datasets, splits and seeds): per dataset,
  method, kernel and circuit, the same rule, once over the full layer grid
  1..8 (as Fig. 4) and once over the photonic layer grid only;
* verdict per dataset, method and kernel: the best photonic score is
  ``better`` / ``comparable`` / ``worse`` than the min-max range of the
  gate-based circuit scores of the matching kernel family; the RBF score of
  the gate-based grid is listed alongside. Because that range is wide, the number of
  gate circuits the photonic best beats and whether it reaches the gate
  median are listed too;
* symmetric view: the photonic encoding scores are summarised like the gate
  circuit scores (min, median, max), and the photonic median is compared with
  the gate median. Best-vs-range verdicts set one selected score against a
  spread of unselected ones, which favours the photonic side.

Outputs (``--out-dir``):

``<label>_photonic_per_encoding.csv``
    Selected layer count and test score per photonic encoding and rule.
``<label>_comparison.csv``
    One row per dataset, method, photonic kernel, rule and gate layer grid.
``<label>_photonic_best_by_kernel.csv``
    Best photonic score per dataset, method and rule, one column per
    photonic kernel (threshold vs PNR, one- vs two-body).
``<label>_stage_a.png`` (at most ``PANEL_DATASET_LIMIT`` datasets)
    Per dataset: gate-based circuit scores (boxes), photonic encodings
    (points) and the RBF score (line), paper rule, full gate layer grid.
``<label>_families.png`` (more datasets)
    Per family, method and kernel group, against the dataset variable: range
    and median of the gate-based circuits and, side by side, of the photonic
    encodings per kernel (each at its best layer count), and RBF.

Example::

    python papers/quantum_kernel_benchmark/utils/compare_photonic.py \\
        --photonic-config configs/photonic_grid_reduced_merlin.json \\
        --photonic-sweep-dir papers/quantum_kernel_benchmark/outdir/<photonic sweep> \\
        --gate-config configs/performance_grid_original.json \\
        --gate-sweep-dir papers/quantum_kernel_benchmark/outdir/sweep_original_offset0_attempt3 ... \\
        --out-dir papers/quantum_kernel_benchmark/results --label photonic_stage_a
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
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parents[1]
for path in (REPO_ROOT, PROJECT_DIR, PROJECT_DIR / "utils"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from summarize_performance import (  # noqa: E402
    load_config_with_defaults,
    load_sweeps,
    select_layers,
)

# Photonic kernel label -> gate-based kernel family it is compared with.
GATE_COUNTERPART = {
    "FQK": "FQK",
    "PQK-C1": "PQK",
    "PQK-C12": "PQK",
    "PQK-N1": "PQK",
    "PQK-N12": "PQK",
}
INK = "#0b0b0b"
MUTED_INK = "#52514e"
GRID = "#d9d8d4"
GATE_BOX_COLOR = "#a9c4e8"
BASELINE_COLOR = "#eb6834"
# Photonic encodings: architecture by marker, photon number by fill.
ENCODING_MARKERS = {"PhotonicMesh": "o", "PhotonicBeamSplitter": "s"}
PHOTON_FILLS = {2: "#0f7a55", 3: "#ffffff"}
# The per-dataset panel figure stays readable up to this many datasets.
PANEL_DATASET_LIMIT = 6
# Family figure: gate-based circuits in neutral gray, photonic kernels in
# colour (reference palette slots blue, aqua, violet; blue and violet never
# share a panel). Body order also by marker, detector also by dash, so no
# series is identified by colour alone.
GATE_RANGE_COLOR = "#c3c2b7"
GATE_MEDIAN_COLOR = "#52514e"
PHOTONIC_STYLES = {
    "FQK": {"color": "#2a78d6", "marker": "o", "linestyle": "-"},
    "PQK-C1": {"color": "#1baf7a", "marker": "o", "linestyle": "-"},
    "PQK-C12": {"color": "#6250d6", "marker": "s", "linestyle": "-"},
    "PQK-N1": {"color": "#1baf7a", "marker": "o", "linestyle": "--"},
    "PQK-N12": {"color": "#6250d6", "marker": "s", "linestyle": "--"},
}
PHOTONIC_LABELS = {
    "FQK": "photonic FQK",
    "PQK-C1": "photonic PQK C1 (threshold, one-body)",
    "PQK-C12": "photonic PQK C12 (threshold, one- + two-body)",
    "PQK-N1": "photonic PQK N1 (PNR, one-body)",
    "PQK-N12": "photonic PQK N12 (PNR, one- + two-body)",
}
# Family figure: one panel per kernel group, (title, photonic kernels). Within
# a panel the bars of a dataset are, left to right, the gate-based circuits of
# the matching kernel family and then these photonic kernels in this order.
FAMILY_PANELS = (
    ("FQK", ("FQK",)),
    ("PQK, threshold", ("PQK-C1", "PQK-C12")),
    ("PQK, PNR", ("PQK-N1", "PQK-N12")),
)
# Fraction of the unit dataset spacing covered by the bars of one dataset, and
# the fraction of each bar slot that is filled (the rest separates bars).
FAMILY_GROUP_WIDTH = 0.84
FAMILY_BAR_FILL = 0.82


def label_photonic_rows(table: pd.DataFrame) -> pd.DataFrame:
    """Return photonic rows with ``kernel`` = kernel label and ``circuit`` = encoding.

    Parameters
    ----------
    table : pandas.DataFrame
        Rows of a photonic sweep (``load_sweeps`` output).

    Returns
    -------
    pandas.DataFrame
        Copy with ``kernel`` in ``GATE_COUNTERPART`` and ``circuit`` of the form
        ``<architecture>-n<photons>``; the architecture is kept in
        ``architecture``.

    Raises
    ------
    ValueError
        If a row is not photonic.
    """
    if table["num_photons"].isna().any():
        raise ValueError("The photonic table holds rows without num_photons.")
    labelled = table.copy()
    labelled["architecture"] = labelled["circuit"]
    labelled["kernel"] = [
        kernel if kernel == "FQK" else f"{kernel}-{measurement}"
        for kernel, measurement in zip(labelled["kernel"], labelled["measurement"])
    ]
    labelled["circuit"] = [
        f"{architecture}-n{int(photons)}"
        for architecture, photons in zip(
            labelled["architecture"], labelled["num_photons"]
        )
    ]
    unknown = set(labelled["kernel"]) - set(GATE_COUNTERPART)
    if unknown:
        raise ValueError(f"Unexpected photonic kernels {sorted(unknown)}.")
    return labelled


def _verdict(
    photonic_best: float, low: float, high: float, higher_is_better: bool
) -> str:
    if low <= photonic_best <= high:
        return "comparable"
    better = photonic_best > high if higher_is_better else photonic_best < low
    return "better" if better else "worse"


def comparison_table(
    photonic: pd.DataFrame, gate: pd.DataFrame, photonic_layers: list[int]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the selection rules and the verdict of the adaptation plan.

    Parameters
    ----------
    photonic : pandas.DataFrame
        Photonic rows (``load_sweeps`` output of the photonic sweep).
    gate : pandas.DataFrame
        Gate-based rows with classical baselines; only the datasets
        of ``photonic`` are used.
    photonic_layers : list of int
        Layer grid of the photonic sweep (for the like-for-like gate grid).

    Returns
    -------
    tuple of pandas.DataFrame
        ``(per_encoding, comparison)``, see the module docstring.

    Raises
    ------
    ValueError
        If a dataset or model of the photonic sweep has no gate-based or RBF
        counterpart.
    """
    labelled = label_photonic_rows(photonic)
    per_encoding = select_layers(labelled)
    per_encoding["architecture"] = per_encoding["circuit"].str.rsplit("-n", n=1).str[0]
    per_encoding["num_photons"] = (
        per_encoding["circuit"].str.rsplit("-n", n=1).str[1].astype(int)
    )

    datasets = set(labelled["dataset"])
    gate = gate[gate["dataset"].isin(datasets)]
    missing = datasets - set(gate["dataset"])
    if missing:
        raise ValueError(f"No gate-based rows for datasets {sorted(missing)}.")
    quantum_gate = gate[gate["circuit"].notna()]
    classical = gate[gate["circuit"].isna()]
    gate_grids = {
        "gate_layers_all": select_layers(quantum_gate),
        "gate_layers_photonic": select_layers(
            quantum_gate[quantum_gate["num_layers"].isin(photonic_layers)]
        ),
    }

    rows = []
    keys = ["dataset", "family", "variable", "task", "method", "kernel", "rule"]
    for group_keys, group in per_encoding.groupby(keys):
        entry = dict(zip(keys, group_keys))
        higher_is_better = entry["task"] == "classification"
        scores = group["primary"].to_numpy(dtype=float)
        best_index = int(np.argmax(scores) if higher_is_better else np.argmin(scores))
        rbf = classical[
            (classical["dataset"] == entry["dataset"])
            & (classical["method"] == entry["method"])
        ]["primary"]
        if len(rbf) != 1:
            raise ValueError(
                f"Expected one RBF row for {entry['dataset']} {entry['method']}."
            )
        for grid_name, selected in gate_grids.items():
            circuits = selected[
                (selected["dataset"] == entry["dataset"])
                & (selected["method"] == entry["method"])
                & (selected["kernel"] == GATE_COUNTERPART[entry["kernel"]])
                & (selected["rule"] == entry["rule"])
            ]["primary"].to_numpy(dtype=float)
            if len(circuits) == 0:
                raise ValueError(f"No gate-based circuits for {entry} ({grid_name}).")
            low, high = float(circuits.min()), float(circuits.max())
            gate_median = float(np.median(circuits))
            photonic_best = float(scores[best_index])
            photonic_median = float(np.median(scores))
            if higher_is_better:
                circuits_beaten = int((photonic_best > circuits).sum())
                reaches_median = photonic_best >= gate_median
                median_beats_median = photonic_median > gate_median
            else:
                circuits_beaten = int((photonic_best < circuits).sum())
                reaches_median = photonic_best <= gate_median
                median_beats_median = photonic_median < gate_median
            rows.append(
                {
                    **entry,
                    "gate_grid": grid_name,
                    "photonic_best": photonic_best,
                    "photonic_best_encoding": group["circuit"].iloc[best_index],
                    "photonic_median": photonic_median,
                    "photonic_min": float(scores.min()),
                    "photonic_max": float(scores.max()),
                    "photonic_median_beats_gate_median": bool(median_beats_median),
                    "photonic_n_encodings": len(scores),
                    "gate_min": low,
                    "gate_median": gate_median,
                    "gate_max": high,
                    "gate_n_circuits": len(circuits),
                    "gate_circuits_beaten": circuits_beaten,
                    "reaches_gate_median": bool(reaches_median),
                    "rbf": float(rbf.iloc[0]),
                    "verdict": _verdict(photonic_best, low, high, higher_is_better),
                }
            )
    comparison = pd.DataFrame(rows).sort_values(
        ["task", "family", "method", "kernel", "rule", "gate_grid"], ignore_index=True
    )
    return per_encoding, comparison


def best_by_kernel(comparison: pd.DataFrame) -> pd.DataFrame:
    """Return the best photonic score per dataset, method and rule, one column per kernel.

    Parameters
    ----------
    comparison : pandas.DataFrame
        Output of :func:`comparison_table`.

    Returns
    -------
    pandas.DataFrame
        Columns ``dataset``, ``family``, ``variable``, ``task``, ``method``,
        ``rule`` and one column per photonic kernel label.
    """
    # The photonic best does not depend on the gate layer grid; take one.
    rows = comparison[comparison["gate_grid"] == "gate_layers_all"]
    table = rows.pivot_table(
        index=["dataset", "family", "variable", "task", "method", "rule"],
        columns="kernel",
        values="photonic_best",
    )
    table.columns.name = None
    return table.reset_index()


def plot_stage_a(
    per_encoding: pd.DataFrame, gate: pd.DataFrame, path: Path, title: str
) -> None:
    """Draw one panel per dataset: gate boxes, photonic points, RBF line (paper rule).

    Raises
    ------
    ValueError
        If a photon number has no marker fill in ``PHOTON_FILLS``.
    """
    unstyled = {int(n) for n in per_encoding["num_photons"]} - set(PHOTON_FILLS)
    if unstyled:
        raise ValueError(
            f"The per-dataset figure has fills for {sorted(PHOTON_FILLS)} photons, "
            f"not {sorted(unstyled)}."
        )
    gate_selected = select_layers(gate[gate["circuit"].notna()])
    gate_selected = gate_selected[gate_selected["rule"] == "paper_best_test"]
    photonic = per_encoding[per_encoding["rule"] == "paper_best_test"]
    classical = gate[gate["circuit"].isna()]
    datasets = list(dict.fromkeys(photonic.sort_values(["task", "family"])["dataset"]))
    figure, axes = plt.subplots(1, len(datasets), figsize=(3.4 * len(datasets), 3.6))
    axes = np.atleast_1d(axes)
    for axis, dataset in zip(axes, datasets):
        rows = photonic[photonic["dataset"] == dataset]
        task = rows["task"].iloc[0]
        models = sorted(set(zip(rows["method"], rows["kernel"])))
        for position, (method, kernel) in enumerate(models):
            circuits = gate_selected[
                (gate_selected["dataset"] == dataset)
                & (gate_selected["method"] == method)
                & (gate_selected["kernel"] == GATE_COUNTERPART[kernel])
            ]["primary"]
            axis.boxplot(
                [circuits.to_numpy()],
                positions=[position],
                widths=0.55,
                patch_artist=True,
                manage_ticks=False,
                boxprops={"facecolor": GATE_BOX_COLOR, "edgecolor": GATE_BOX_COLOR},
                whiskerprops={"color": MUTED_INK, "linewidth": 0.8},
                capprops={"color": MUTED_INK, "linewidth": 0.8},
                medianprops={"color": INK, "linewidth": 1.0},
                flierprops={
                    "marker": "o",
                    "markersize": 2.5,
                    "markeredgecolor": "none",
                    "markerfacecolor": "#a9a8a3",
                },
                zorder=2,
            )
            points = rows[(rows["method"] == method) & (rows["kernel"] == kernel)]
            for offset, (_, point) in zip(
                np.linspace(-0.18, 0.18, len(points)), points.iterrows()
            ):
                axis.plot(
                    position + offset,
                    point["primary"],
                    marker=ENCODING_MARKERS[point["architecture"]],
                    markersize=6,
                    markerfacecolor=PHOTON_FILLS[int(point["num_photons"])],
                    markeredgecolor="#0f7a55",
                    markeredgewidth=1.2,
                    linestyle="none",
                    zorder=3,
                )
            rbf = classical[
                (classical["dataset"] == dataset) & (classical["method"] == method)
            ]["primary"]
            axis.hlines(
                rbf.iloc[0],
                position - 0.35,
                position + 0.35,
                color=BASELINE_COLOR,
                linewidth=1.6,
                zorder=4,
            )
        axis.set_xticks(range(len(models)))
        # "PQK-C12" split over two lines keeps six labels per panel apart.
        axis.set_xticklabels(
            [f"{m}\n{k.replace('-', chr(10))}" for m, k in models], fontsize=7
        )
        axis.set_title(dataset, fontsize=9, color=INK)
        axis.set_ylabel(
            "test ROC-AUC"
            if task == "classification"
            else "test MSE (targets in [0, 1])",
            fontsize=8,
            color=MUTED_INK,
        )
        if task == "regression":
            axis.set_yscale("log")
        # Narrow log ranges get labelled minor ticks; style them like the major ones.
        axis.tick_params(which="both", colors=MUTED_INK, labelsize=7)
        axis.grid(axis="y", color=GRID, linewidth=0.6)
        for spine in axis.spines.values():
            spine.set_color(GRID)
    handles = [
        plt.Rectangle(
            (0, 0), 1, 1, color=GATE_BOX_COLOR, label="gate-based, 9 circuits"
        ),
        plt.Line2D([], [], color=BASELINE_COLOR, linewidth=1.6, label="RBF"),
    ] + [
        plt.Line2D(
            [],
            [],
            marker=ENCODING_MARKERS[a],
            linestyle="none",
            markersize=6,
            markerfacecolor=PHOTON_FILLS[n],
            markeredgecolor="#0f7a55",
            label=f"{a}, {n} photons",
        )
        for a in ENCODING_MARKERS
        for n in PHOTON_FILLS
    ]
    figure.legend(
        handles=handles, loc="lower center", ncol=6, fontsize=7, frameon=False
    )
    figure.suptitle(title, fontsize=9, color=INK)
    figure.tight_layout(rect=(0, 0.08, 1, 0.94))
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _range_bars(axis, positions, low, high, middle, width, color) -> None:
    """Draw min-max bars with a dark median tick at the given x positions."""
    axis.bar(
        positions,
        high - low,
        bottom=low,
        width=width,
        color=color,
        linewidth=0,
        zorder=2,
    )
    axis.hlines(
        middle,
        positions - width / 2,
        positions + width / 2,
        color=INK,
        linewidth=1.1,
        zorder=4,
    )


def plot_family_overview(comparison: pd.DataFrame, path: Path, title: str) -> None:
    """Draw score vs dataset variable per family and method (paper rule, layers 1..8).

    Each family-method pair gets one panel per kernel group of
    ``FAMILY_PANELS`` (FQK, threshold PQK, PNR PQK). Per dataset, bars side by
    side show the min-max range and median (dark tick) of the gate-based
    circuits (gray) and of the photonic encodings of each kernel (colour),
    every circuit or encoding at its own best layer count, so both sides are
    summarised the same way. RBF: orange line. Kernel groups without photonic
    rows are not drawn.

    Parameters
    ----------
    comparison : pandas.DataFrame
        Output of :func:`comparison_table`.
    path : pathlib.Path
        Output image.
    title : str
        Figure title.
    """
    rows = comparison[
        (comparison["rule"] == "paper_best_test")
        & (comparison["gate_grid"] == "gate_layers_all")
    ]
    groups = list(
        rows.sort_values(["task", "family", "method"], ascending=[False, True, True])
        .groupby(["family", "method"], sort=False)
        .groups
    )
    panels = []
    for family, method in groups:
        group_rows = rows[(rows["family"] == family) & (rows["method"] == method)]
        for panel_title, kernels in FAMILY_PANELS:
            subset = group_rows[group_rows["kernel"].isin(kernels)]
            if len(subset):
                panels.append((family, method, panel_title, kernels, subset))
    columns = 6
    figure_rows = int(np.ceil(len(panels) / columns))
    figure, axes = plt.subplots(
        figure_rows, columns, figsize=(3.4 * columns, 2.9 * figure_rows), squeeze=False
    )
    for axis, (family, method, panel_title, kernels, subset) in zip(axes.flat, panels):
        task = subset["task"].iloc[0]
        slot_width = FAMILY_GROUP_WIDTH / (1 + len(kernels))
        bar_width = FAMILY_BAR_FILL * slot_width
        offsets = (np.arange(1 + len(kernels)) - len(kernels) / 2) * slot_width
        # The gate range of a dataset is the same for every photonic kernel
        # of one gate-based kernel family.
        gate = subset.drop_duplicates("dataset").sort_values("variable")
        gate_positions = gate["variable"].to_numpy(dtype=float)
        _range_bars(
            axis,
            gate_positions + offsets[0],
            gate["gate_min"].to_numpy(dtype=float),
            gate["gate_max"].to_numpy(dtype=float),
            gate["gate_median"].to_numpy(dtype=float),
            bar_width,
            GATE_RANGE_COLOR,
        )
        for offset, kernel in zip(offsets[1:], kernels):
            kernel_rows = subset[subset["kernel"] == kernel].sort_values("variable")
            _range_bars(
                axis,
                kernel_rows["variable"].to_numpy(dtype=float) + offset,
                kernel_rows["photonic_min"].to_numpy(dtype=float),
                kernel_rows["photonic_max"].to_numpy(dtype=float),
                kernel_rows["photonic_median"].to_numpy(dtype=float),
                bar_width,
                PHOTONIC_STYLES[kernel]["color"],
            )
        axis.plot(
            gate_positions,
            gate["rbf"],
            color=BASELINE_COLOR,
            linewidth=1.3,
            zorder=3,
        )
        axis.set_title(f"{family}, {method}: {panel_title}", fontsize=9, color=INK)
        axis.set_xlabel("dataset variable", fontsize=8, color=MUTED_INK)
        # Dataset variables (d, D, m) are integers; NH3 has a single one, for
        # which an integer locator would still draw fractional ticks.
        variables = gate["variable"].unique()
        if len(variables) == 1:
            axis.set_xticks(variables)
            axis.set_xlim(variables[0] - 1, variables[0] + 1)
        else:
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.set_ylabel(
            "test ROC-AUC" if task == "classification" else "test MSE",
            fontsize=8,
            color=MUTED_INK,
        )
        if task == "regression":
            axis.set_yscale("log")
        axis.tick_params(which="both", colors=MUTED_INK, labelsize=7)
        axis.grid(axis="y", color=GRID, linewidth=0.6)
        axis.set_axisbelow(True)
        for spine in axis.spines.values():
            spine.set_color(GRID)
    for axis in list(axes.flat)[len(panels) :]:
        axis.set_visible(False)
    handles = [
        Patch(color=GATE_RANGE_COLOR, label="gate-based: range over the 9 circuits"),
        Patch(
            color=PHOTONIC_STYLES["FQK"]["color"],
            label="photonic FQK: range over the encodings",
        ),
        Patch(
            color=PHOTONIC_STYLES["PQK-C1"]["color"],
            label="photonic PQK one-body (C1 / N1)",
        ),
        Patch(
            color=PHOTONIC_STYLES["PQK-C12"]["color"],
            label="photonic PQK one- + two-body (C12 / N12)",
        ),
        plt.Line2D([], [], color=INK, linewidth=1.1, label="median (tick)"),
        plt.Line2D([], [], color=BASELINE_COLOR, linewidth=1.3, label="RBF"),
    ]
    figure.legend(
        handles=handles, loc="lower center", ncol=6, fontsize=8, frameon=False
    )
    figure.suptitle(title, fontsize=10, color=INK)
    figure.tight_layout(rect=(0, 0.04, 1, 0.97))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--photonic-config", required=True)
    parser.add_argument("--photonic-sweep-dir", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--gate-config", default="configs/performance_grid_original.json"
    )
    parser.add_argument("--gate-sweep-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--label", required=True)
    args = parser.parse_args(argv)

    photonic_cfg = load_config_with_defaults(args.photonic_config)
    photonic = load_sweeps(args.photonic_sweep_dir, photonic_cfg)
    gate = load_sweeps(args.gate_sweep_dir, load_config_with_defaults(args.gate_config))
    if set(photonic["seed_offset"]) != {0} or set(gate["seed_offset"]) != {0}:
        raise ValueError("The adaptation plan compares seed offset 0 only.")
    per_encoding, comparison = comparison_table(
        photonic, gate, [int(n) for n in photonic_cfg["num_layers"]]
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    per_encoding.to_csv(
        args.out_dir / f"{args.label}_photonic_per_encoding.csv", index=False
    )
    comparison.to_csv(args.out_dir / f"{args.label}_comparison.csv", index=False)
    best_by_kernel(comparison).to_csv(
        args.out_dir / f"{args.label}_photonic_best_by_kernel.csv", index=False
    )
    photonic_datasets = set(photonic["dataset"])
    if len(photonic_datasets) <= PANEL_DATASET_LIMIT:
        plot_stage_a(
            per_encoding,
            gate[gate["dataset"].isin(photonic_datasets)],
            args.out_dir / f"{args.label}_stage_a.png",
            "MerLin photonic adaptation (points) vs gate-based circuits (boxes) and "
            "RBF (line); layer count with the best test score; one seed",
        )
    else:
        plot_family_overview(
            comparison,
            args.out_dir / f"{args.label}_families.png",
            "MerLin photonic encodings vs gate-based circuits: range (bar) and median "
            "(tick) over circuits or encodings, each at the layer count with the best "
            "test score; RBF line; one seed",
        )
    counts = comparison.groupby(["rule", "gate_grid", "verdict"]).size()
    print(counts.to_string())


if __name__ == "__main__":
    main()
