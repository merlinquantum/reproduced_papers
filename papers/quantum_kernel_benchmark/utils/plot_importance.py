"""Hyperparameter importances of the E3 studies (paper Figs. 5 and 6).

Each E3 study tunes ``n_layers`` and ``n_qubits`` together with the other
hyperparameters and stores Optuna's fANOVA importances (normalized to sum to
one). The photonic counterpart (MerLin adaptation, ``photonic_importance_merlin.json``)
tunes ``n_layers`` and the photon number ``n_photons`` instead; its PQK boxes
pool the four photonic measurements, as the gate-based boxes pool circuits. The paper reports one importance for the feature width
w_e = f_max - f_min (Eq. 9), while the search samples ``min_range`` and
``max_range`` separately (as QKMTuner does). The main figures use the sum of
the two importances as the importance of w_e. As a check, the importances are
recomputed from the saved trial histories with the search space written as
(w_e, centre of the feature range); ``<label>_importance_we_check.csv``
compares the two.

Writes to ``--out-dir``:

* ``<label>_importances.csv``: one row per study and hyperparameter;
* ``<label>_importance_medians.csv``: median and IQR per dataset (regression)
  or family (classification), model and hyperparameter, with the rank of the
  median within the model;
* ``<label>_fig5_importance_regression.png`` and
  ``<label>_fig6_importance_classification.png``;
* ``<label>_importance_we_check.csv``.

Example::

    python papers/quantum_kernel_benchmark/utils/plot_importance.py \\
        --config configs/importance_original.json \\
        --sweep-dir papers/quantum_kernel_benchmark/outdir/<sweep> [...] \\
        --out-dir papers/quantum_kernel_benchmark/results \\
        --label importance_offset0 --scope "..."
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
import optuna  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parents[1]
for path in (REPO_ROOT, PROJECT_DIR, PROJECT_DIR / "utils"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from plot_performance import GRID, INK, MODEL_COLORS, MUTED_INK  # noqa: E402
from summarize_performance import load_config_with_defaults, load_sweeps  # noqa: E402

# Hyperparameter -> (Optuna parameter names whose importances add up to it,
# label in the paper's notation). Order of the paper's x axes.
HYPERPARAMETERS = {
    "C": (("C",), "C"),
    "lambda": (("alpha",), "λ"),
    "epsilon": (("epsilon",), "ε"),
    "gamma": (("outer_gamma",), "γ"),
    "n_layers": (("num_layers",), "n_layers"),
    "n_qubits": (("num_qubits",), "n_qubits"),
    "n_photons": (("num_photons",), "n_photons"),
    "w_e": (("min_range", "max_range"), "w_e"),
}
REGRESSION_PANELS = (
    ("friedman_d5", "(a) Friedman, d=5"),
    ("qfmnist_d5", "(b) QFMNIST, d=5"),
    ("nh3_pes_g32n-1M", "(c) NH3-PES"),
)
CLASSIFICATION_PANELS = (
    ("two_curves_diff", "(a) two curves diff, D=2-20"),
    ("hidden_manifold_diff", "(b) hidden manifold diff, m=2-20"),
)
MODELS = (("FQK", "KRR"), ("FQK", "SVR"), ("PQK", "KRR"), ("PQK", "SVR"))
CLASSIFIERS = (("FQK", "SVC"), ("PQK", "SVC"))
# Paper Figs. 5 and 6: whiskers at half the interquartile range.
WHISKER_IQR_FRACTION = 0.5
# Sampling scale of each Optuna parameter (lib/hpo.py), needed to rebuild the
# search space for the w_e check.
LOG_SCALE_PARAMETERS = {"alpha", "C", "epsilon", "outer_gamma", "num_layers"}


def importance_table(table: pd.DataFrame) -> pd.DataFrame:
    """One row per study and hyperparameter, w_e = min_range + max_range.

    Parameters
    ----------
    table : pandas.DataFrame
        Output of ``summarize_performance.load_sweeps`` for an
        architecture-tuned sweep.

    Returns
    -------
    pandas.DataFrame
        Columns ``study_id``, ``dataset``, ``family``, ``task``, ``kernel``,
        ``measurement``, ``method``, ``circuit``, ``hyperparameter``,
        ``importance``. A
        hyperparameter that a study does not tune (for example ``n_qubits``
        of ZFeatureMap) has no row.

    Raises
    ------
    ValueError
        If a study's importances do not sum to one.
    """
    quantum = table[table["circuit"].notna()]
    records = []
    for row in quantum.itertuples(index=False):
        row = row._asdict()
        importances = {
            key[len("importance_") :]: value
            for key, value in row.items()
            if key.startswith("importance_") and pd.notna(value)
        }
        total = sum(importances.values())
        if not np.isclose(total, 1.0, atol=1e-6):
            raise ValueError(f"Importances of {row['study_id']} sum to {total}.")
        for name, (sources, _) in HYPERPARAMETERS.items():
            present = [importances[s] for s in sources if s in importances]
            if not present:
                continue
            if len(present) != len(sources):
                raise ValueError(f"{row['study_id']} has only part of {sources}.")
            records.append(
                {
                    "study_id": row["study_id"],
                    "dataset": row["dataset"],
                    "family": row["family"],
                    "task": row["task"],
                    "kernel": row["kernel"],
                    "measurement": row["measurement"],
                    "method": row["method"],
                    "circuit": row["circuit"],
                    "hyperparameter": name,
                    "importance": float(sum(present)),
                }
            )
    return pd.DataFrame(records)


def importance_medians(importances: pd.DataFrame) -> pd.DataFrame:
    """Median, quartiles and median rank per group, model and hyperparameter."""
    importances = importances.copy()
    # Regression: one panel per dataset; classification: one per family.
    importances["group"] = importances["dataset"].where(
        importances["task"] == "regression", importances["family"]
    )
    summary = (
        importances.groupby(["group", "task", "kernel", "method", "hyperparameter"])[
            "importance"
        ]
        .describe(percentiles=[0.25, 0.5, 0.75])
        .reset_index()
        .rename(columns={"50%": "median", "25%": "q25", "75%": "q75", "count": "n"})
    )
    summary["rank_of_median"] = summary.groupby(["group", "kernel", "method"])[
        "median"
    ].rank(ascending=False, method="min")
    return summary[
        [
            "group",
            "task",
            "kernel",
            "method",
            "hyperparameter",
            "n",
            "median",
            "q25",
            "q75",
            "rank_of_median",
        ]
    ]


def _draw_importance_panel(axis, rows: pd.DataFrame, models: tuple) -> None:
    names = [h for h in HYPERPARAMETERS if h in set(rows["hyperparameter"])]
    width = 0.84 / len(models)
    for position, (kernel, method) in enumerate(models):
        model_rows = rows[(rows["kernel"] == kernel) & (rows["method"] == method)]
        positions, data = [], []
        for index, name in enumerate(names):
            values = model_rows[model_rows["hyperparameter"] == name]["importance"]
            if values.empty:
                continue
            positions.append(index + (position - (len(models) - 1) / 2) * width)
            data.append(values.to_numpy())
        color = MODEL_COLORS[(kernel, method)]
        axis.boxplot(
            data,
            positions=positions,
            widths=width * 0.82,
            whis=WHISKER_IQR_FRACTION,
            patch_artist=True,
            manage_ticks=False,
            boxprops={"facecolor": color, "edgecolor": color, "linewidth": 0.8},
            whiskerprops={"color": MUTED_INK, "linewidth": 0.8},
            capprops={"color": MUTED_INK, "linewidth": 0.8},
            medianprops={
                "color": "#fcfcfb" if method != "SVR" else INK,
                "linewidth": 1.2,
            },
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
            label=f"Q{method}-{kernel}",
        )
    for boundary in range(len(names) - 1):
        axis.axvline(boundary + 0.5, color=GRID, linewidth=0.7, zorder=0)
    axis.set_xlim(-0.5, len(names) - 0.5)
    axis.set_xticks(range(len(names)))
    axis.set_xticklabels([HYPERPARAMETERS[n][1] for n in names], fontsize=9)
    axis.set_ylim(-0.02, 1.02)
    axis.set_ylabel("hyperparameter importance (fANOVA)", color=MUTED_INK)
    axis.tick_params(colors=MUTED_INK, labelsize=8)
    for spine in axis.spines.values():
        spine.set_color(GRID)


def plot_importance(
    importances: pd.DataFrame,
    panels: tuple,
    models: tuple,
    key: str,
    title: str,
    scope: str,
    path: Path,
) -> None:
    """One panel per dataset (``key="dataset"``) or family (``key="family"``)."""
    figure, axes = plt.subplots(
        1, len(panels), figsize=(6.2 * len(panels), 4.6), squeeze=False
    )
    for axis, (value, panel_title) in zip(axes[0], panels):
        rows = importances[importances[key] == value]
        if rows.empty:
            raise ValueError(f"No importances for {key}={value}.")
        _draw_importance_panel(axis, rows, models)
        circuits = rows["circuit"].nunique()
        datasets = rows["dataset"].nunique()
        encodings = (
            "architectures"
            if "n_photons" in set(rows["hyperparameter"])
            else "circuits"
        )
        axis.set_title(
            f"{panel_title} ({datasets} dataset(s) x {circuits} {encodings})",
            fontsize=10,
            color=INK,
        )
    axes[0][-1].legend(
        loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, frameon=False
    )
    figure.suptitle(
        f"{title}; w_e = importance(min_range) + importance(max_range); whiskers at "
        f"{WHISKER_IQR_FRACTION} IQR as in the paper\nScope: {scope}",
        fontsize=10,
        color=INK,
    )
    figure.tight_layout()
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)


def width_importance_from_trials(trials: list[dict], seed: int) -> tuple[float, float]:
    """fANOVA importance of w_e with the search space written as (w_e, centre).

    Parameters
    ----------
    trials : list of dict
        Trial history of one study (``trials/<index>.json``).
    seed : int
        Seed of the fANOVA random forest.

    Returns
    -------
    tuple of float
        Normalized importances of w_e and of the range centre.
    """
    completed = [t for t in trials if t["state"] == "COMPLETE"]
    rewritten = []
    for trial in completed:
        params = dict(trial["params"])
        low, high = params.pop("min_range"), params.pop("max_range")
        params["w_e"] = high - low
        params["range_centre"] = (high + low) / 2
        rewritten.append((params, trial["value"]))
    distributions = {}
    for name in rewritten[0][0]:
        values = [params[name] for params, _ in rewritten]
        if all(isinstance(v, int) for v in values):
            distributions[name] = optuna.distributions.IntDistribution(
                min(values),
                max(values) if max(values) > min(values) else min(values) + 1,
                log=name in LOG_SCALE_PARAMETERS,
            )
        else:
            low, high = min(values), max(values)
            distributions[name] = optuna.distributions.FloatDistribution(
                low,
                high if high > low else low + 1e-12,
                log=name in LOG_SCALE_PARAMETERS,
            )
    study = optuna.create_study(direction="maximize")
    study.add_trials(
        [
            optuna.trial.create_trial(
                params=params, distributions=distributions, value=value
            )
            for params, value in rewritten
        ]
    )
    importances = optuna.importance.get_param_importances(
        study, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=seed)
    )
    return float(importances["w_e"]), float(importances["range_centre"])


def width_importance_check(
    importances: pd.DataFrame, sweep_dirs: list[Path], seed: int
) -> pd.DataFrame:
    """Compare the summed w_e importance with the (w_e, centre) recomputation."""
    trial_files = {}
    for sweep_dir in sweep_dirs:
        for path in sweep_dir.glob("**/trials/*.json"):
            record = json.loads(path.read_text(encoding="utf-8"))
            trial_files[record["study_id"]] = record["trials"]
    summed = importances[importances["hyperparameter"] == "w_e"].set_index("study_id")
    missing = set(summed.index) - set(trial_files)
    if missing:
        raise ValueError(
            f"{len(missing)} studies have no trial file, e.g. {sorted(missing)[:3]}."
        )
    records = []
    for study_id, row in summed.iterrows():
        width, centre = width_importance_from_trials(trial_files[study_id], seed)
        records.append(
            {
                "study_id": study_id,
                "group": row["dataset"]
                if row["task"] == "regression"
                else row["family"],
                "kernel": row["kernel"],
                "method": row["method"],
                "w_e_summed": row["importance"],
                "w_e_reparameterized": width,
                "range_centre_reparameterized": centre,
            }
        )
    return pd.DataFrame(records)


def main(argv: list[str] | None = None) -> None:
    """Write the importance tables, Figs. 5 and 6 and the w_e check."""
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

    cfg = load_config_with_defaults(args.config)
    table = load_sweeps(args.sweep_dir, cfg)
    importances = importance_table(table)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    importances.to_csv(args.out_dir / f"{args.label}_importances.csv", index=False)
    medians = importance_medians(importances)
    medians.to_csv(args.out_dir / f"{args.label}_importance_medians.csv", index=False)
    plot_importance(
        importances,
        REGRESSION_PANELS,
        MODELS,
        "dataset",
        f"{args.title_prefix}Hyperparameter importance, regression (paper Fig. 5)",
        args.scope,
        args.out_dir / f"{args.label}_fig5_importance_regression.png",
    )
    plot_importance(
        importances,
        CLASSIFICATION_PANELS,
        CLASSIFIERS,
        "family",
        f"{args.title_prefix}Hyperparameter importance, classification (paper Fig. 6)",
        args.scope,
        args.out_dir / f"{args.label}_fig6_importance_classification.png",
    )
    check = width_importance_check(
        importances, args.sweep_dir, int(cfg["seeds"]["sampler"])
    )
    check.to_csv(args.out_dir / f"{args.label}_importance_we_check.csv", index=False)
    print(medians.to_string(index=False))
    print(
        check.groupby(["group", "kernel", "method"])[
            ["w_e_summed", "w_e_reparameterized", "range_centre_reparameterized"]
        ]
        .median()
        .to_string()
    )


if __name__ == "__main__":
    main()
