"""Recalculate the headline numbers of the gate-based runs from the raw study rows.

A check independent of the summary scripts: it
reads every ``results.jsonl`` line directly, does not import ``utils/``, and
computes the Table 1 coefficients with its own semi-partial Spearman instead
of pingouin. It then compares the results with the committed CSVs:

- the full model table of the gate-based grid (``<label>_model_summary.csv``: n, median,
  quartiles, minimum and maximum over circuits per dataset, kernel, method
  and layer rule);
- the counts behind claims C1 (FQK / PQK interquartile ranges overlap) and
  C2 (best quantum median against the better RBF model);
- Table 1 of E6 (``<label>_table1.csv``).

Example (paper folder)::

    python utils/recheck_headline_numbers.py \\
        --orig-sweep-dir outdir/sweep_original_offset0_attempt3 ... \\
        --pqk-sweep-dir outdir/sweep_pqk_design_offset0_cpu ... \\
        --json-out results/headline_recheck_offset0.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULT_GLOBS = ("shard_*/run_*/results.jsonl", "worker_*/run_*/results.jsonl")
QUANTUM_KERNELS = ("FQK", "PQK")
# Layer rules of the paper's Fig. 4 (best test score, as the paper does) and
# of the fair variant (best CV objective). Both select per circuit.
LAYER_RULES = {"paper_best_test": "test_signed", "fair_best_cv": "cv_objective"}
SUMMARY_COLUMNS = ("n", "median", "q25", "q75", "minimum", "maximum")
# Both comparisons recompute the committed values from the same rows (Table 1
# with a different algorithm than pingouin), so they must agree to rounding.
SUMMARY_TOLERANCE = 1e-12
TABLE1_TOLERANCE = 1e-12


def load_rows(sweep_dirs: list[Path]) -> pd.DataFrame:
    """Read every finished study of the given sweep directories.

    Parameters
    ----------
    sweep_dirs : list of pathlib.Path
        Sweep directories with ``shard_*`` or ``worker_*`` run folders.

    Returns
    -------
    pandas.DataFrame
        One row per study with ``score`` (test MSE or test ROC-AUC) and
        ``higher_is_better``.

    Raises
    ------
    ValueError
        If no row is found, a study appears twice or a score is not finite.
    """
    paths = [
        path
        for sweep_dir in sweep_dirs
        for pattern in RESULT_GLOBS
        for path in sorted(Path(sweep_dir).glob(pattern))
        if path.stat().st_size
    ]
    if not paths:
        raise ValueError(f"No results.jsonl in {[str(d) for d in sweep_dirs]}.")
    # precise_float: the default parser rounds the last digit, which moves
    # near-ties between layer counts under the CV rule.
    rows = pd.concat(
        [pd.read_json(p, lines=True, precise_float=True) for p in paths],
        ignore_index=True,
    )
    duplicated = int(rows["study_id"].duplicated().sum())
    if duplicated:
        raise ValueError(f"{duplicated} studies appear more than once.")
    rows["higher_is_better"] = rows["task"] == "classification"
    rows["score"] = np.where(
        rows["higher_is_better"], rows["roc_auc_test"], rows["mse_test"]
    )
    if not np.isfinite(rows["score"].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite test score in the study rows.")
    return rows


def best_layer_per_circuit(
    rows: pd.DataFrame, fewest_layers_on_tie: bool = True
) -> pd.DataFrame:
    """Pick one layer count per circuit and model under both layer rules.

    Parameters
    ----------
    rows : pandas.DataFrame
        Output of :func:`load_rows`.
    fewest_layers_on_tie : bool
        Exactly tied scores (frequent for the CV objective of SVC, where
        several layer counts reach the same ROC-AUC) go to the fewest layers,
        as in ``summarize_performance.py`` (rows in study order, first
        maximum). False takes the most layers, to measure how much the tie
        rule matters. Default value is True.

    Returns
    -------
    pandas.DataFrame
        One row per dataset, kernel, method, circuit and rule.
    """
    quantum = rows[rows["kernel"].isin(QUANTUM_KERNELS)].copy()
    quantum["test_signed"] = np.where(
        quantum["higher_is_better"], quantum["score"], -quantum["score"]
    )
    quantum = quantum.sort_values("num_layers", ascending=fewest_layers_on_tie)
    selected = []
    for (dataset, kernel, method, circuit), group in quantum.groupby(
        ["dataset", "kernel", "method", "circuit"]
    ):
        for rule, column in LAYER_RULES.items():
            chosen = group.loc[group[column].idxmax()]
            selected.append(
                {
                    "dataset": dataset,
                    "kernel": kernel,
                    "method": method,
                    "circuit": circuit,
                    "rule": rule,
                    "score": chosen["score"],
                    "higher_is_better": chosen["higher_is_better"],
                }
            )
    return pd.DataFrame(selected)


def model_table(rows: pd.DataFrame, fewest_layers_on_tie: bool = True) -> pd.DataFrame:
    """Distribution over circuits per dataset, kernel, method and rule.

    ``fewest_layers_on_tie`` is passed to :func:`best_layer_per_circuit`.
    """
    selected = best_layer_per_circuit(rows, fewest_layers_on_tie)
    records = []
    for (dataset, kernel, method, rule), group in selected.groupby(
        ["dataset", "kernel", "method", "rule"]
    ):
        values = group["score"].to_numpy(dtype=float)
        q25, median, q75 = np.percentile(values, [25, 50, 75])
        records.append(
            {
                "dataset": dataset,
                "kernel": kernel,
                "method": method,
                "rule": rule,
                "n": len(values),
                "median": median,
                "q25": q25,
                "q75": q75,
                "minimum": values.min(),
                "maximum": values.max(),
                "higher_is_better": bool(group["higher_is_better"].iloc[0]),
            }
        )
    classical = rows[~rows["kernel"].isin(QUANTUM_KERNELS)]
    for (dataset, kernel, method), group in classical.groupby(
        ["dataset", "kernel", "method"]
    ):
        value = float(group["score"].median())
        records.append(
            {
                "dataset": dataset,
                "kernel": kernel,
                "method": method,
                "rule": "single_configuration",
                "n": len(group),
                "median": value,
                "q25": value,
                "q75": value,
                "minimum": float(group["score"].min()),
                "maximum": float(group["score"].max()),
                "higher_is_better": bool(group["higher_is_better"].iloc[0]),
            }
        )
    return pd.DataFrame(records)


def compare_model_table(table: pd.DataFrame, committed: pd.DataFrame) -> dict:
    """Largest difference per column against the committed model summary."""
    keys = ["dataset", "kernel", "method", "rule"]
    merged = table.merge(
        committed, on=keys, how="outer", suffixes=("", "_committed"), indicator=True
    )
    unmatched = int((merged["_merge"] != "both").sum())
    differences = {
        column: float(np.abs(merged[column] - merged[f"{column}_committed"]).max())
        for column in SUMMARY_COLUMNS
    }
    return {
        "rows": len(table),
        "unmatched_rows": unmatched,
        "max_abs_difference": differences,
    }


def claim_counts(table: pd.DataFrame) -> dict:
    """C1 overlap counts and C2 quantum-versus-RBF counts per layer rule."""
    counts = {}
    classical = table[table["rule"] == "single_configuration"]
    for rule in LAYER_RULES:
        quantum = table[table["rule"] == rule]
        overlap = favour_pqk = pairs = 0
        for _, group in quantum.groupby(["dataset", "method"]):
            fqk = group[group["kernel"] == "FQK"].iloc[0]
            pqk = group[group["kernel"] == "PQK"].iloc[0]
            pairs += 1
            if max(fqk["q25"], pqk["q25"]) <= min(fqk["q75"], pqk["q75"]):
                overlap += 1
                continue
            if fqk["higher_is_better"]:
                favour_pqk += pqk["median"] > fqk["median"]
            else:
                favour_pqk += pqk["median"] < fqk["median"]
        quantum_wins = 0
        datasets = sorted(table["dataset"].unique())
        for dataset in datasets:
            medians = quantum[quantum["dataset"] == dataset]
            baselines = classical[classical["dataset"] == dataset]
            if medians["higher_is_better"].iloc[0]:
                quantum_wins += medians["median"].max() > baselines["median"].max()
            else:
                quantum_wins += medians["median"].min() < baselines["median"].min()
        counts[rule] = {
            "C1_pairs": pairs,
            "C1_iqr_overlap": overlap,
            "C1_non_overlapping_favour_pqk": favour_pqk,
            "C2_datasets": len(datasets),
            "C2_quantum_median_beats_rbf": int(quantum_wins),
        }
    return counts


def semi_partial_spearman(indicator, score, covariates) -> float:
    """Spearman correlation of ``indicator`` with ``score`` after removing the
    covariates from ``score`` only (rank, then least-squares residual)."""
    design = np.column_stack(
        [np.ones(len(score))] + [stats.rankdata(c) for c in covariates]
    )
    ranked_score = stats.rankdata(score)
    coefficients, *_ = np.linalg.lstsq(design, ranked_score, rcond=None)
    residual = ranked_score - design @ coefficients
    return float(np.corrcoef(stats.rankdata(indicator), residual)[0, 1])


def table1(rows: pd.DataFrame) -> pd.DataFrame:
    """Table 1 coefficients: each outer kernel and operator against the score."""
    rows = rows.assign(feature_width=rows["param_max_range"] - rows["param_min_range"])
    records = []
    for dataset, group in rows.groupby("dataset"):
        covariates = ["num_layers", "param_C", "feature_width"]
        if group["task"].iloc[0] == "regression":
            covariates.append("param_epsilon")
        covariate_values = [group[c].to_numpy(dtype=float) for c in covariates]
        for column in ("outer_kernel", "measurement"):
            for choice in sorted(group[column].unique()):
                indicator = (group[column] == choice).to_numpy(dtype=float)
                records.append(
                    {
                        "dataset": dataset,
                        "choice_type": column,
                        "choice": choice,
                        "rho": semi_partial_spearman(
                            indicator,
                            group["score"].to_numpy(dtype=float),
                            covariate_values,
                        ),
                    }
                )
    return pd.DataFrame(records)


def compare_table1(recomputed: pd.DataFrame, committed: pd.DataFrame) -> dict:
    """Agreement with the committed Table 1 and with the paper's values."""
    keys = ["dataset", "choice_type", "choice"]
    merged = recomputed.merge(
        committed, on=keys, how="outer", suffixes=("", "_committed"), indicator=True
    )
    strong = merged[merged["paper_rho"].abs() >= 0.1]
    return {
        "rows": len(recomputed),
        "unmatched_rows": int((merged["_merge"] != "both").sum()),
        "max_abs_difference": float(
            np.abs(merged["rho"] - merged["rho_committed"]).max()
        ),
        "spearman_with_paper": float(
            stats.spearmanr(merged["rho"], merged["paper_rho"]).statistic
        ),
        "paper_abs_at_least_0.1": len(strong),
        "same_sign_where_paper_abs_at_least_0.1": int(
            (np.sign(strong["rho"]) == np.sign(strong["paper_rho"])).sum()
        ),
    }


def main(argv: list[str] | None = None) -> int:
    """Print the recheck report; exit 1 if a committed table does not match."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--orig-sweep-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--pqk-sweep-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--results-dir", type=Path, default=PROJECT_DIR / "results")
    parser.add_argument("--orig-label", default="original_grid_offset0")
    parser.add_argument("--pqk-label", default="pqk_design_offset0")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    orig_rows = load_rows(args.orig_sweep_dir)
    table = model_table(orig_rows)
    committed_summary = pd.read_csv(
        args.results_dir / f"{args.orig_label}_model_summary.csv"
    )
    pqk_rows = load_rows(args.pqk_sweep_dir)
    committed_table1 = pd.read_csv(args.results_dir / f"{args.pqk_label}_table1.csv")
    report = {
        "orig_studies": len(orig_rows),
        "orig_studies_by_device": orig_rows["device"]
        .fillna("not recorded")
        .value_counts()
        .to_dict(),
        "model_summary": compare_model_table(table, committed_summary),
        "claims": claim_counts(table),
        "claims_if_ties_take_most_layers": claim_counts(
            model_table(orig_rows, fewest_layers_on_tie=False)
        ),
        "pqk_studies": len(pqk_rows),
        "table1": compare_table1(table1(pqk_rows), committed_table1),
    }
    summary_ok = report["model_summary"]["unmatched_rows"] == 0 and all(
        v <= SUMMARY_TOLERANCE
        for v in report["model_summary"]["max_abs_difference"].values()
    )
    table1_ok = (
        report["table1"]["unmatched_rows"] == 0
        and report["table1"]["max_abs_difference"] <= TABLE1_TOLERANCE
    )
    report["matches_committed"] = bool(summary_ok and table1_ok)
    # pandas counts and numpy sums are numpy scalars; .item() makes them JSON.
    text = json.dumps(report, indent=2, default=lambda value: value.item())
    if args.json_out is not None:
        args.json_out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["matches_committed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
