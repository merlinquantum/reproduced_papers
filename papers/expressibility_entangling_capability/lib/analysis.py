"""Comparison of reproduced descriptors with the paper's reported values.

All functions read the ``summary`` list of a run's ``metrics.json`` (mean and
sample standard deviation over seeds) and return plain dictionaries, so the
utilities in ``utils/`` can write them to ``results/`` as JSON or Markdown.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from . import paper_values as paper


def load_summary(run_dir: str | Path) -> dict[tuple, dict]:
    """Index a run's seed summary by ``(circuit, n_qubits, layers, n_pairs)``.

    Raises
    ------
    FileNotFoundError
        If the run has no ``metrics.json``.
    ValueError
        If the run did not complete.
    """
    run_dir = Path(run_dir)
    status = json.loads((run_dir / "run_status.json").read_text(encoding="utf-8"))
    if status["status"] != "COMPLETED":
        raise ValueError(f"{run_dir} has status {status['status']}, not COMPLETED")
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    return {
        (entry["circuit"], entry["n_qubits"], entry["layers"], entry["n_pairs"]): entry
        for entry in metrics["summary"]
    }


def _entry(
    summary: dict, circuit: str, n_qubits: int, layers: int | None, n_pairs: int
) -> dict:
    key = (circuit, n_qubits, layers, n_pairs)
    if key not in summary:
        raise KeyError(f"Run has no summary entry for {key}")
    return summary[key]


def agreement(
    ours_mean: float, ours_std: float | None, paper_value: float, rounding: float
) -> dict:
    """Classify agreement with a paper value.

    ``within_tolerance`` uses the tolerance ``2 * seed_std + rounding``: two
    seed standard deviations of our mean plus the half-width of the paper's
    printed rounding. The paper reports single unseeded estimates, so its own
    sampling noise (comparable to our seed std) is absorbed by the factor 2.
    """
    std = ours_std or 0.0
    tolerance = 2.0 * std + rounding
    difference = ours_mean - paper_value
    return {
        "ours_mean": ours_mean,
        "ours_std": ours_std,
        "paper": paper_value,
        "difference": difference,
        "relative_difference": difference / paper_value if paper_value else None,
        "tolerance": tolerance,
        "within_tolerance": abs(difference) <= tolerance,
    }


def table_ii_comparison(summary: dict, n_pairs: int = 5000) -> dict:
    """Table II rows (n = 4, L = 1) and the CRZ-versus-CRX direction checks (C4)."""
    rows = {}
    for circuit, (paper_expr, paper_ent) in paper.TABLE_II.items():
        entry = _entry(summary, circuit, 4, 1, n_pairs)
        rows[circuit] = {
            "expressibility": agreement(
                entry["expressibility_mean"],
                entry["expressibility_std"],
                paper_expr,
                paper.TABLE_ROUNDING,
            ),
            "entangling_capability": agreement(
                entry["entangling_capability_mean"],
                entry["entangling_capability_std"],
                paper_ent,
                paper.TABLE_ROUNDING,
            ),
        }
    pairs = []
    for crz, crx in paper.TABLE_II_CRZ_CRX_PAIRS:
        crz_entry, crx_entry = (
            _entry(summary, crz, 4, 1, n_pairs),
            _entry(summary, crx, 4, 1, n_pairs),
        )
        expr_gap = crz_entry["expressibility_mean"] - crx_entry["expressibility_mean"]
        ent_gap = (
            crx_entry["entangling_capability_mean"]
            - crz_entry["entangling_capability_mean"]
        )
        expr_noise = np.hypot(
            crz_entry["expressibility_std"], crx_entry["expressibility_std"]
        )
        ent_noise = np.hypot(
            crz_entry["entangling_capability_std"],
            crx_entry["entangling_capability_std"],
        )
        pairs.append(
            {
                "crz": crz,
                "crx": crx,
                "crx_more_expressible": bool(expr_gap > 0),
                "expr_gap_over_noise": float(expr_gap / expr_noise),
                "crx_more_entangling": bool(ent_gap > 0),
                "ent_gap_over_noise": float(ent_gap / ent_noise),
            }
        )
    return {"rows": rows, "crz_crx_pairs": pairs}


def ordering_comparison(
    summary: dict,
    n_qubits: int,
    paper_order: tuple[str, ...],
    metric: str,
    n_pairs: int = 5000,
) -> dict:
    """Spearman correlation between our L = 1 ranking and a figure's x-axis order.

    ``paper_order`` lists circuits in increasing paper rank. For expressibility
    figures the axis is decreasing D_KL, so our D_KL is negated before ranking.
    """
    sign = -1.0 if metric == "expressibility" else 1.0
    ours = [
        sign * _entry(summary, circuit, n_qubits, 1, n_pairs)[f"{metric}_mean"]
        for circuit in paper_order
    ]
    rho, p_value = spearmanr(np.arange(len(paper_order)), ours)
    our_order = [paper_order[index] for index in np.argsort(ours, kind="stable")]
    return {
        "metric": metric,
        "n_qubits": n_qubits,
        "paper_order": list(paper_order),
        "our_order": our_order,
        "spearman_rho": float(rho),
        "spearman_p": float(p_value),
    }


def table_iii_comparison(summary: dict, n_pairs: int = 5000) -> dict:
    """Table III rows (Fig. 5 configurations)."""
    rows = {}
    for configuration, (paper_expr, paper_ent) in paper.TABLE_III.items():
        entry = _entry(summary, configuration, 4, 1, n_pairs)
        rows[configuration] = {
            "expressibility": agreement(
                entry["expressibility_mean"],
                entry["expressibility_std"],
                paper_expr,
                0.0005,
            ),
            "entangling_capability": agreement(
                entry["entangling_capability_mean"],
                entry["entangling_capability_std"],
                paper_ent,
                paper.TABLE_ROUNDING,
            ),
        }
    return rows


def fig1_comparison(summary: dict) -> dict:
    """Fig. 1c D_KL for every pair count present in the run."""
    pair_counts = sorted({key[3] for key in summary if key[1] == 1})
    result = {}
    for n_pairs in pair_counts:
        rows = {}
        for circuit, paper_value in paper.FIG1_KL.items():
            layers = None if circuit == "haar" else 1
            entry = _entry(summary, circuit, 1, layers, n_pairs)
            rows[circuit] = agreement(
                entry["expressibility_mean"],
                entry["expressibility_std"],
                paper_value,
                0.005,
            )
        result[str(n_pairs)] = rows
    return result
