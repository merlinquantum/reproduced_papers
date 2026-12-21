"""Fair comparison: quantum and photonic kernels against a classical
baseline with a matched selection budget (claim C2).

Applies rules that were fixed before any of the comparison runs:

* pools per seed offset, dataset and method: the classical baseline ``C``
  (RBF, Matern 3/2, RationalQuadratic: 3 candidates), gate FQK and gate PQK
  (9 circuits x ``n_layers`` 1..8: 72 candidates each) and the photonic
  adaptation FQK, PQK C1 / C12 / N1 / N12 (2 architectures x photons
  2..min(5, d + 1) x ``n_layers`` 1..8);
* primary rule ``matched_k3``: the expected test score of the CV-best
  candidate of a uniform random 3-subset of the pool (the classical pool has
  3 candidates, so both sides select among 3). Candidates are sorted by CV
  objective, best first, ties to the lower study index; rank ``i`` of ``n``
  is the CV-best of a random 3-subset with probability
  ``C(n - i, 2) / C(n, 3)``;
* secondary rule ``full_pool_cv``: the CV-best candidate of the whole pool
  (selection budget not matched);
* reference ``rbf_only``: the full-pool CV pick against the paper's single
  RBF model, as in the paper's Fig. 4;
* effect per dataset: ``log10(MSE_quantum / MSE_C)`` (negative = quantum
  better) or ``ROC-AUC_quantum - ROC-AUC_C`` (positive = quantum better),
  with a tie band of a factor 1.1 in MSE and 0.02 in ROC-AUC;
* per family x method x system (seed offset 0): counts, median effect and
  IQR, two-sided Wilcoxon signed-rank test over the family's datasets, Holm
  correction over the gate cells and, separately, the photonic cells;
* seeds: mean and standard deviation over offsets 0, 1, 2 on the five
  seed datasets (one per family); an effect is stable when it is on the same side of the tie band
  in all seeds;
* C2 outcome from the gate cells of the primary rule.

Outputs (``--out-dir``, prefixed with ``--label``):

``_pool_scores.csv``
    Score of every system per seed, dataset, method and rule, with the pool
    size.
``_effects.csv``
    Effect against the classical baseline and its side of the tie band.
``_cells.csv``
    Family x method x system statistics at seed offset 0.
``_seeds.csv``
    Effects over seeds on the seed datasets, with the stability flag.
``_timing.csv``
    Study wall-clock time per kernel and node (from ``wall_seconds``).
``_rbf_rerun_check.csv``
    The new RBF studies against the gate-grid RBF studies (same seeds).
``_verdict.json``
    The C2 outcome and the cells it rests on.
``_effects.png``, ``_seeds.png``
    Effects per family and method (primary rule) and per seed on the seed datasets.

Example (paper folder, ``PYTHONPATH=../..``)::

    python utils/compare_fair.py \\
        --gate-sweep-dir outdir/sweep_original_offset0_attempt3 ... \\
        --photonic-sweep-dir outdir/sweep_photonic_full_offset0_cluster ... \\
        --classical-sweep-dir outdir/sweep_fair_baseline_classical_offset0 \\
        --seed-gate-sweep-dir outdir/sweep_fair_seeds_e1min_offset1 ... \\
        --seed-photonic-sweep-dir outdir/sweep_fair_seeds_e1min_merlin_offset1 ... \\
        --out-dir results --label fair_comparison
"""

from __future__ import annotations

import argparse
import json
import sys
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parents[1]
for path in (REPO_ROOT, PROJECT_DIR, PROJECT_DIR / "utils"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from summarize_performance import load_config_with_defaults, load_sweeps  # noqa: E402

SUBSET_SIZE = 3
MSE_TIE_FACTOR = 1.1
ROC_AUC_TIE = 0.02
SIGNIFICANCE = 0.05
CLASSICAL = "classical"
RBF_ONLY = "RBF (paper baseline)"
CLASSICAL_KERNELS = ("gaussian", "matern", "rationalquadratic")
GATE_SYSTEMS = ("gate FQK", "gate PQK")
PHOTONIC_SYSTEMS = (
    "photonic FQK",
    "photonic PQK C1",
    "photonic PQK C12",
    "photonic PQK N1",
    "photonic PQK N12",
)
QUANTUM_SYSTEMS = GATE_SYSTEMS + PHOTONIC_SYSTEMS
RULES = ("matched_k3", "full_pool_cv", "rbf_only")
GATE_POOL_SIZE = 72
CELL_ORDER = (
    ("friedman", "KRR"),
    ("friedman", "SVR"),
    ("qfmnist", "KRR"),
    ("qfmnist", "SVR"),
    ("nh3_pes", "KRR"),
    ("nh3_pes", "SVR"),
    ("two_curves_diff", "SVC"),
    ("hidden_manifold_diff", "SVC"),
)
FAMILY_LABELS = {
    "friedman": "Friedman",
    "qfmnist": "QFMNIST",
    "nh3_pes": "NH3-PES",
    "two_curves_diff": "two curves diff",
    "hidden_manifold_diff": "hidden manifold diff",
}
SYSTEM_LABELS = {
    "gate FQK": "gate FQK",
    "gate PQK": "gate PQK",
    "photonic FQK": "phot. FQK",
    "photonic PQK C1": "phot. C1",
    "photonic PQK C12": "phot. C12",
    "photonic PQK N1": "phot. N1",
    "photonic PQK N12": "phot. N12",
}
INK = "#0b0b0b"
MUTED_INK = "#52514e"
GRID = "#d9d8d4"
TIE_BAND_COLOR = "#ecebe7"
GATE_COLOR = "#52514e"
# Photonic kernels keep their colours from compare_photonic.py; the x
# axis names every system, so no series is identified by colour alone.
SYSTEM_COLORS = {
    "gate FQK": GATE_COLOR,
    "gate PQK": GATE_COLOR,
    "photonic FQK": "#2a78d6",
    "photonic PQK C1": "#1baf7a",
    "photonic PQK C12": "#6250d6",
    "photonic PQK N1": "#1baf7a",
    "photonic PQK N12": "#6250d6",
}


def system_name(row: pd.Series, source: str) -> str:
    """Name of the pool a study belongs to.

    Parameters
    ----------
    row : pandas.Series
        One study row of :func:`summarize_performance.load_sweeps`.
    source : str
        ``"gate"`` or ``"photonic"`` for quantum studies; ignored for
        classical ones.

    Returns
    -------
    str
        ``"classical"`` for the classical kernels, otherwise one of
        :data:`QUANTUM_SYSTEMS`.
    """
    if row["kernel"] == CLASSICAL:
        return CLASSICAL
    if row["kernel"] == "FQK":
        return f"{source} FQK"
    if source == "gate":
        return "gate PQK"
    return f"photonic PQK {row['measurement']}"


def subset_pick_weights(pool_size: int, subset_size: int = SUBSET_SIZE) -> np.ndarray:
    """Probability that the candidate of each CV rank is the CV-best of a random subset.

    Parameters
    ----------
    pool_size : int
        Number of candidates ``n``.
    subset_size : int
        Size ``k`` of the subset drawn uniformly without replacement.
        Default value is 3.

    Returns
    -------
    numpy.ndarray
        ``w[i - 1] = C(n - i, k - 1) / C(n, k)`` for ranks ``i = 1..n``
        (rank 1 = best CV objective); the weights sum to 1.

    Raises
    ------
    ValueError
        If the pool is smaller than the subset.
    """
    if pool_size < subset_size:
        raise ValueError(
            f"Pool of {pool_size} candidates is smaller than {subset_size}."
        )
    total = comb(pool_size, subset_size)
    return np.array(
        [
            comb(pool_size - rank, subset_size - 1) / total
            for rank in range(1, pool_size + 1)
        ]
    )


def pool_scores(pool: pd.DataFrame) -> dict[str, float]:
    """Test score of one pool under the matched and the full-pool rule.

    Parameters
    ----------
    pool : pandas.DataFrame
        Candidates with ``cv_objective`` (maximized), ``study_index`` and
        ``primary`` (test score).

    Returns
    -------
    dict
        ``matched_k3`` (expected test score of the CV-best of a random
        3-subset) and ``full_pool_cv`` (test score of the CV-best candidate).
    """
    ranked = pool.sort_values(["cv_objective", "study_index"], ascending=[False, True])
    test = ranked["primary"].to_numpy(dtype=float)
    weights = subset_pick_weights(len(ranked))
    return {"matched_k3": float(weights @ test), "full_pool_cv": float(test[0])}


def expected_pool_size(system: str, task: str, num_features: int) -> int:
    """Planned number of candidates of a pool (fails loudly on a partial pool)."""
    if system == CLASSICAL:
        return len(CLASSICAL_KERNELS)
    if system in GATE_SYSTEMS:
        return GATE_POOL_SIZE
    photon_counts = [n for n in (2, 3, 4, 5) if n <= num_features + 1]
    return 2 * len(photon_counts) * 8


def score_pools(rows: pd.DataFrame) -> pd.DataFrame:
    """Score every system per seed offset, dataset and method.

    Parameters
    ----------
    rows : pandas.DataFrame
        Study rows with a ``system`` column (see :func:`system_name`).

    Returns
    -------
    pandas.DataFrame
        One row per seed offset, dataset, method, system and rule with
        ``score`` and ``pool_size``. The classical baseline has the same score
        under both rules; ``RBF (paper baseline)`` is its RBF candidate alone.

    Raises
    ------
    ValueError
        If a pool does not have its planned number of candidates.
    """
    keys = ["seed_offset", "family", "variable", "dataset", "task", "method", "system"]
    records = []
    for values, pool in rows.groupby(keys, sort=True):
        info = dict(zip(keys, values))
        planned = expected_pool_size(
            info["system"], info["task"], int(pool["num_features"].iloc[0])
        )
        if len(pool) != planned:
            raise ValueError(
                f"Pool {info} has {len(pool)} candidates, planned {planned}."
            )
        for rule, score in pool_scores(pool).items():
            records.append(
                {**info, "rule": rule, "score": score, "pool_size": len(pool)}
            )
        if info["system"] == CLASSICAL:
            rbf = pool[pool["outer_kernel"] == "gaussian"]
            records.append(
                {
                    **info,
                    "system": RBF_ONLY,
                    "rule": "rbf_only",
                    "score": float(rbf["primary"].iloc[0]),
                    "pool_size": 1,
                }
            )
    return pd.DataFrame(records)


def effect(quantum: float, classical: float, task: str) -> float:
    """Quantum-versus-classical effect: log10 MSE ratio or ROC-AUC difference."""
    if task == "regression":
        return float(np.log10(quantum / classical))
    return float(quantum - classical)


def side(value: float, task: str) -> str:
    """``quantum better``, ``tie`` or ``classical better`` against the tie band."""
    if task == "regression":
        band = np.log10(MSE_TIE_FACTOR)
        if value < -band:
            return "quantum better"
        return "classical better" if value > band else "tie"
    if value > ROC_AUC_TIE:
        return "quantum better"
    return "classical better" if value < -ROC_AUC_TIE else "tie"


def effects_table(scores: pd.DataFrame) -> pd.DataFrame:
    """Effect of every quantum system against the classical baseline.

    The ``matched_k3`` and ``full_pool_cv`` rules compare with the classical
    baseline ``C`` (CV-best of the three classical kernels); ``rbf_only``
    compares the full-pool CV pick with the RBF model alone.
    """
    keys = ["seed_offset", "family", "variable", "dataset", "task", "method"]
    classical = scores[scores["system"] == CLASSICAL].query("rule == 'matched_k3'")
    rbf = scores[scores["system"] == RBF_ONLY]
    reference = {
        "matched_k3": classical,
        "full_pool_cv": classical,
        "rbf_only": rbf,
    }
    records = []
    quantum = scores[scores["system"].isin(QUANTUM_SYSTEMS)]
    for rule, baseline in reference.items():
        quantum_rule = "full_pool_cv" if rule == "rbf_only" else rule
        merged = quantum[quantum["rule"] == quantum_rule].merge(
            baseline[keys + ["score"]].rename(columns={"score": "classical_score"}),
            on=keys,
            how="left",
            validate="many_to_one",
        )
        if merged["classical_score"].isna().any():
            missing = merged[merged["classical_score"].isna()][keys].drop_duplicates()
            raise ValueError(
                f"No classical score for {missing.to_dict('records')[:3]}."
            )
        for _, row in merged.iterrows():
            value = effect(row["score"], row["classical_score"], row["task"])
            records.append(
                {
                    **{key: row[key] for key in keys},
                    "system": row["system"],
                    "rule": rule,
                    "quantum_score": row["score"],
                    "classical_score": row["classical_score"],
                    "effect": value,
                    "side": side(value, row["task"]),
                }
            )
    return pd.DataFrame(records)


def holm(p_values: list[float]) -> list[float]:
    """Holm-adjusted p-values (NaN entries are left out and stay NaN)."""
    indexed = [(p, i) for i, p in enumerate(p_values) if np.isfinite(p)]
    indexed.sort()
    adjusted = [float("nan")] * len(p_values)
    running = 0.0
    count = len(indexed)
    for order, (p, i) in enumerate(indexed):
        running = max(running, min(1.0, (count - order) * p))
        adjusted[i] = running
    return adjusted


def cell_table(effects: pd.DataFrame) -> pd.DataFrame:
    """Family x method x system statistics at seed offset 0.

    Returns
    -------
    pandas.DataFrame
        Counts per side, median effect and quartiles, Wilcoxon p, Holm p
        (over the gate cells and over the photonic cells, per rule; NH3 has
        no test) and the cell decision: ``quantum advantage``, ``classical
        advantage`` or ``no clear difference``.
    """
    records = []
    offset0 = effects[effects["seed_offset"] == 0]
    for rule in RULES:
        for system in QUANTUM_SYSTEMS:
            for family, method in CELL_ORDER:
                cell = offset0[
                    (offset0["rule"] == rule)
                    & (offset0["system"] == system)
                    & (offset0["family"] == family)
                    & (offset0["method"] == method)
                ]
                if cell.empty:
                    continue
                values = cell["effect"].to_numpy(dtype=float)
                testable = len(values) > 1 and np.any(values != 0)
                p_value = (
                    float(wilcoxon(values, zero_method="wilcox").pvalue)
                    if testable
                    else float("nan")
                )
                counts = cell["side"].value_counts()
                records.append(
                    {
                        "rule": rule,
                        "system": system,
                        "group": "gate" if system in GATE_SYSTEMS else "photonic",
                        "family": family,
                        "method": method,
                        "task": cell["task"].iloc[0],
                        "n_datasets": len(values),
                        "quantum_better": int(counts.get("quantum better", 0)),
                        "tie": int(counts.get("tie", 0)),
                        "classical_better": int(counts.get("classical better", 0)),
                        "median_effect": float(np.median(values)),
                        "q25_effect": float(np.quantile(values, 0.25)),
                        "q75_effect": float(np.quantile(values, 0.75)),
                        "wilcoxon_p": p_value,
                    }
                )
    table = pd.DataFrame(records)
    table["holm_p"] = np.nan
    for _, part in table.groupby(["rule", "group"]):
        table.loc[part.index, "holm_p"] = holm(part["wilcoxon_p"].tolist())
    decisions = []
    for _, row in table.iterrows():
        direction = side(row["median_effect"], row["task"])
        if not np.isfinite(row["holm_p"]) or row["holm_p"] > SIGNIFICANCE:
            decisions.append("no clear difference")
        elif direction == "quantum better":
            decisions.append("quantum advantage")
        elif direction == "classical better":
            decisions.append("classical advantage")
        else:
            decisions.append("no clear difference")
    table["decision"] = decisions
    return table


def seed_table(effects: pd.DataFrame) -> pd.DataFrame:
    """Seed-dataset effects over seed offsets with mean, std and the stability flag."""
    offsets = sorted(effects["seed_offset"].unique())
    seeded = effects[
        effects["dataset"].isin(
            effects[effects["seed_offset"] != 0]["dataset"].unique()
        )
    ]
    records = []
    keys = ["family", "dataset", "task", "method", "system", "rule"]
    for values, group in seeded.groupby(keys):
        if sorted(group["seed_offset"]) != offsets:
            raise ValueError(f"{dict(zip(keys, values))} lacks a seed offset.")
        group = group.sort_values("seed_offset")
        records.append(
            {
                **dict(zip(keys, values)),
                "n_seeds": len(group),
                "effects": ";".join(f"{v:.6g}" for v in group["effect"]),
                "effect_mean": float(group["effect"].mean()),
                "effect_std": float(group["effect"].std(ddof=1)),
                "quantum_mean": float(group["quantum_score"].mean()),
                "quantum_std": float(group["quantum_score"].std(ddof=1)),
                "classical_mean": float(group["classical_score"].mean()),
                "classical_std": float(group["classical_score"].std(ddof=1)),
                "sides": ";".join(group["side"]),
                "stable": group["side"].nunique() == 1,
            }
        )
    return pd.DataFrame(records)


def c2_verdict(cells: pd.DataFrame, seeds: pd.DataFrame) -> dict:
    """C2 outcome from the 12 gate cells of the primary rule.

    A cell is flagged when its family's seed-dataset effect (same method, system,
    primary rule) is not stable over the seeds. Flagged cells "decide the
    outcome" when dropping them from the quantum-advantage count changes the
    outcome; the outcome is then ``UNRESOLVED``.
    """
    gate = cells[
        (cells["rule"] == "matched_k3")
        & (cells["group"] == "gate")
        & (cells["family"] != "nh3_pes")
    ].copy()
    primary_seeds = seeds[seeds["rule"] == "matched_k3"].set_index(
        ["family", "method", "system"]
    )
    gate["flagged"] = [
        not bool(primary_seeds.loc[(row.family, row.method, row.system), "stable"])
        for row in gate.itertuples()
    ]
    cell_count = len(gate)

    def outcome(advantages: int) -> str:
        if advantages == 0:
            return "SUPPORTED"
        return "PARTIALLY_SUPPORTED" if advantages < cell_count / 2 else "UNSUPPORTED"

    advantage = gate["decision"] == "quantum advantage"
    result = outcome(int(advantage.sum()))
    if outcome(int((advantage & ~gate["flagged"]).sum())) != result:
        result = "UNRESOLVED"
    return {
        "claim": "C2",
        "outcome": result,
        "gate_cells": cell_count,
        "quantum_advantage_cells": int(advantage.sum()),
        "classical_advantage_cells": int(
            (gate["decision"] == "classical advantage").sum()
        ),
        "flagged_cells": gate.loc[
            gate["flagged"], ["family", "method", "system"]
        ].to_dict("records"),
        "cells": gate[
            [
                "family",
                "method",
                "system",
                "median_effect",
                "holm_p",
                "decision",
                "flagged",
            ]
        ].to_dict("records"),
    }


def timing_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Study wall-clock time per seed offset, system, classical kernel and device."""
    rows = rows.copy()
    rows["candidate"] = rows["system"].where(
        rows["system"] != CLASSICAL, "classical " + rows["outer_kernel"].astype(str)
    )
    grouped = rows.groupby(["seed_offset", "candidate", "device"], dropna=False)[
        "wall_seconds"
    ]
    return grouped.agg(
        studies="count",
        cpu_hours=lambda s: s.sum() / 3600,
        median_seconds="median",
        max_seconds="max",
    ).reset_index()


def rbf_rerun_check(new_rows: pd.DataFrame, gate_rows: pd.DataFrame) -> pd.DataFrame:
    """The new RBF studies against the gate-grid RBF studies (same seeds and data)."""
    keys = ["dataset", "method"]
    new = new_rows[
        (new_rows["kernel"] == CLASSICAL) & (new_rows["outer_kernel"] == "gaussian")
    ]
    old = gate_rows[
        (gate_rows["kernel"] == CLASSICAL) & (gate_rows["seed_offset"] == 0)
    ]
    merged = new[keys + ["primary", "cv_objective", "device"]].merge(
        old[keys + ["primary", "cv_objective", "device"]],
        on=keys,
        suffixes=("_new", "_sorig0"),
        validate="one_to_one",
    )
    merged["relative_difference"] = (
        merged["primary_new"] - merged["primary_sorig0"]
    ).abs() / merged["primary_sorig0"].abs()
    return merged


def plot_effects(
    effects: pd.DataFrame, cells: pd.DataFrame, scope: str, path: Path
) -> None:
    """Per family and method: effect of each quantum system at seed offset 0."""
    figure, axes = plt.subplots(2, 4, figsize=(17, 8.4), constrained_layout=True)
    data = effects[(effects["seed_offset"] == 0) & (effects["rule"] == "matched_k3")]
    for axis, (family, method) in zip(axes.flat, CELL_ORDER):
        cell = data[(data["family"] == family) & (data["method"] == method)]
        task = cell["task"].iloc[0]
        band = np.log10(MSE_TIE_FACTOR) if task == "regression" else ROC_AUC_TIE
        axis.axhspan(-band, band, color=TIE_BAND_COLOR, zorder=0)
        axis.axhline(0, color=MUTED_INK, linewidth=0.8, zorder=1)
        axis.axvline(1.5, color=GRID, linewidth=0.8)
        for position, system in enumerate(QUANTUM_SYSTEMS):
            values = cell.loc[cell["system"] == system, "effect"].to_numpy()
            jitter = np.linspace(-0.16, 0.16, len(values)) if len(values) > 1 else [0.0]
            axis.scatter(
                position + np.asarray(jitter),
                values,
                s=12,
                color=SYSTEM_COLORS[system],
                alpha=0.75,
                linewidths=0,
                zorder=2,
            )
            axis.plot(
                [position - 0.28, position + 0.28],
                [np.median(values)] * 2,
                color=INK,
                linewidth=1.6,
                zorder=3,
            )
            row = cells[
                (cells["rule"] == "matched_k3")
                & (cells["system"] == system)
                & (cells["family"] == family)
                & (cells["method"] == method)
            ]
            if not row.empty and row["decision"].iloc[0] != "no clear difference":
                marker = "Q" if row["decision"].iloc[0] == "quantum advantage" else "C"
                axis.annotate(
                    marker,
                    (position, 1.0),
                    xycoords=("data", "axes fraction"),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=INK,
                    fontweight="bold",
                )
        axis.set_xticks(range(len(QUANTUM_SYSTEMS)))
        axis.set_xticklabels(
            [SYSTEM_LABELS[s] for s in QUANTUM_SYSTEMS],
            rotation=40,
            ha="right",
            fontsize=8,
        )
        datasets = cell["dataset"].nunique()
        axis.set_title(
            f"{FAMILY_LABELS[family]}, {method} ({datasets} dataset{'s' if datasets > 1 else ''})",
            fontsize=9.5,
            color=INK,
            pad=12,
        )
        axis.set_ylabel(
            "log10(MSE quantum / MSE classical)\n< 0: quantum better"
            if task == "regression"
            else "ROC-AUC quantum - classical\n> 0: quantum better",
            fontsize=8,
            color=MUTED_INK,
        )
        axis.tick_params(labelsize=8, colors=MUTED_INK)
        for spine in axis.spines.values():
            spine.set_color(GRID)
    figure.suptitle(
        "Quantum kernels against the classical baseline (RBF / Matern 3/2 / RationalQuadratic, "
        "best by CV) at a matched selection budget (3 candidates each side, selected by CV)\n"
        "Points: datasets; bar: median; shaded: tie band; Q / C above a system: Holm-significant "
        f"quantum / classical advantage. Scope: {scope}",
        fontsize=10,
        color=INK,
    )
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)


def plot_seeds(
    seeds: pd.DataFrame, effects: pd.DataFrame, scope: str, path: Path
) -> None:
    """Seed datasets: the matched effect of each system per seed offset."""
    primary = effects[effects["rule"] == "matched_k3"]
    seeded = seeds[seeds["rule"] == "matched_k3"]
    figure, axes = plt.subplots(2, 4, figsize=(17, 8.4), constrained_layout=True)
    markers = {0: "o", 1: "s", 2: "^"}
    for axis, (family, method) in zip(axes.flat, CELL_ORDER):
        rows = seeded[(seeded["family"] == family) & (seeded["method"] == method)]
        task = rows["task"].iloc[0]
        dataset = rows["dataset"].iloc[0]
        band = np.log10(MSE_TIE_FACTOR) if task == "regression" else ROC_AUC_TIE
        axis.axhspan(-band, band, color=TIE_BAND_COLOR, zorder=0)
        axis.axhline(0, color=MUTED_INK, linewidth=0.8, zorder=1)
        axis.axvline(1.5, color=GRID, linewidth=0.8)
        for position, system in enumerate(QUANTUM_SYSTEMS):
            per_seed = primary[
                (primary["dataset"] == dataset)
                & (primary["method"] == method)
                & (primary["system"] == system)
            ]
            for offset, marker in markers.items():
                value = per_seed.loc[per_seed["seed_offset"] == offset, "effect"]
                axis.scatter(
                    position + (offset - 1) * 0.15,
                    value,
                    marker=marker,
                    s=22,
                    color=SYSTEM_COLORS[system],
                    zorder=2,
                    label=f"seed offset {offset}" if position == 0 else None,
                )
            summary = rows[rows["system"] == system].iloc[0]
            axis.errorbar(
                position + 0.32,
                summary["effect_mean"],
                yerr=summary["effect_std"],
                fmt="_",
                color=INK,
                capsize=2,
                zorder=3,
            )
        # Unstable systems are marked in the tick label, which cannot collide
        # with the panel title.
        stable = rows.set_index("system")["stable"]
        axis.set_xticks(range(len(QUANTUM_SYSTEMS)))
        axis.set_xticklabels(
            [SYSTEM_LABELS[s] + ("" if stable[s] else " *") for s in QUANTUM_SYSTEMS],
            rotation=40,
            ha="right",
            fontsize=8,
        )
        axis.set_title(f"{dataset}, {method}", fontsize=9.5, color=INK)
        axis.set_ylabel(
            "log10(MSE ratio), < 0: quantum better"
            if task == "regression"
            else "ROC-AUC difference, > 0: quantum better",
            fontsize=8,
            color=MUTED_INK,
        )
        axis.tick_params(labelsize=8, colors=MUTED_INK)
        for spine in axis.spines.values():
            spine.set_color(GRID)
    axes.flat[0].legend(fontsize=7, frameon=False, loc="best")
    figure.suptitle(
        "Seed datasets (one per family): matched effect per seed offset (markers) and mean +/- std (black); "
        "shaded: tie band; * after a system: not on the same side of the band in all three "
        f"seeds\nScope: {scope}",
        fontsize=10,
        color=INK,
    )
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)


def load_rows(config: str, sweep_dirs: list[Path], source: str) -> pd.DataFrame:
    """Load one configuration's sweeps and name each study's pool."""
    rows = load_sweeps(sweep_dirs, load_config_with_defaults(config))
    rows["system"] = [system_name(row, source) for _, row in rows.iterrows()]
    return rows


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--gate-config", default="configs/performance_grid_original.json"
    )
    parser.add_argument("--gate-sweep-dir", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--photonic-config", default="configs/photonic_grid_original_merlin.json"
    )
    parser.add_argument("--photonic-sweep-dir", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--classical-config", default="configs/fair_baseline_classical.json"
    )
    parser.add_argument("--classical-sweep-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--seed-gate-config", default="configs/fair_seeds_e1min.json")
    parser.add_argument("--seed-gate-sweep-dir", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--seed-photonic-config", default="configs/fair_seeds_e1min_merlin.json"
    )
    parser.add_argument(
        "--seed-photonic-sweep-dir", type=Path, nargs="+", required=True
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--scope", required=True)
    args = parser.parse_args(argv)

    gate = load_rows(args.gate_config, args.gate_sweep_dir, "gate")
    photonic = load_rows(args.photonic_config, args.photonic_sweep_dir, "photonic")
    classical = load_rows(args.classical_config, args.classical_sweep_dir, "classical")
    seed_gate = load_rows(args.seed_gate_config, args.seed_gate_sweep_dir, "gate")
    seed_photonic = load_rows(
        args.seed_photonic_config, args.seed_photonic_sweep_dir, "photonic"
    )
    for name, table, offsets in (
        ("gate", gate, {0}),
        ("photonic", photonic, {0}),
        ("classical", classical, {0}),
        ("seed gate", seed_gate, {1, 2}),
        ("seed photonic", seed_photonic, {1, 2}),
    ):
        found = {int(v) for v in table["seed_offset"].unique()}
        if found != offsets:
            raise ValueError(
                f"{name} sweeps hold seed offsets {found}, expected {offsets}."
            )

    # The gate-grid RBF studies are replaced by the new classical run (all
    # three kernels from one job); they are kept only for the rerun check.
    rows = pd.concat(
        [
            gate[gate["system"] != CLASSICAL],
            photonic,
            classical,
            seed_gate,
            seed_photonic,
        ],
        ignore_index=True,
    )
    scores = score_pools(rows)
    effects = effects_table(scores)
    cells = cell_table(effects)
    seeds = seed_table(effects)
    verdict = c2_verdict(cells, seeds)
    verdict["scope"] = args.scope

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    prefix = out / args.label
    scores.to_csv(f"{prefix}_pool_scores.csv", index=False)
    effects.to_csv(f"{prefix}_effects.csv", index=False)
    cells.to_csv(f"{prefix}_cells.csv", index=False)
    seeds.to_csv(f"{prefix}_seeds.csv", index=False)
    timing_table(rows).to_csv(f"{prefix}_timing.csv", index=False)
    rbf_rerun_check(classical, gate).to_csv(
        f"{prefix}_rbf_rerun_check.csv", index=False
    )
    Path(f"{prefix}_verdict.json").write_text(
        json.dumps(verdict, indent=2, default=float) + "\n", encoding="utf-8"
    )
    plot_effects(effects, cells, args.scope, Path(f"{prefix}_effects.png"))
    plot_seeds(seeds, effects, args.scope, Path(f"{prefix}_seeds.png"))

    primary = cells[cells["rule"] == "matched_k3"]
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(
            primary[
                [
                    "system",
                    "family",
                    "method",
                    "n_datasets",
                    "quantum_better",
                    "tie",
                    "classical_better",
                    "median_effect",
                    "holm_p",
                    "decision",
                ]
            ].to_string(index=False)
        )
    print(
        json.dumps(
            {
                k: verdict[k]
                for k in (
                    "outcome",
                    "quantum_advantage_cells",
                    "classical_advantage_cells",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
