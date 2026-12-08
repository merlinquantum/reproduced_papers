"""Phase 05 fair comparison: matched controls for the paper's comparative claims.

Implements the Phase 5 comparison protocol, frozen before the analysis:

- cost-matched view of expressibility (Phase 1 cost-confound control) on the
  E10 grid: Pareto fronts against two-qubit gate count and parameter count,
  and the agreement of equal-cost comparisons with the L = 1 ordering (C2);
- CRX/CRZ twins (C4) and NN/CB/AA topologies (C5) with the 2-std tie rule;
- C12: effective dimension (rank of the quantum geometric tensor) of the
  CRX/CRZ twins;
- M1 (MerLin adaptation): butterfly versus brick MZI meshes at equal MZI count;
- a systems table with run counts, scope and wall-clock from run artifacts.
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from . import paper_values as paper
from .circuits import build_circuit
from .statevector import simulate

TIE_FACTOR = 2.0
RANK_TOLERANCE = 1e-8


def load_run(run_dir: str | Path) -> tuple[dict, dict]:
    """Return ``(run_status, metrics)`` of a COMPLETED run.

    Raises
    ------
    ValueError
        If the run is not COMPLETED or a metric value is not finite.
    """
    run_dir = Path(run_dir)
    status = json.loads((run_dir / "run_status.json").read_text(encoding="utf-8"))
    if status["status"] != "COMPLETED":
        raise ValueError(f"{run_dir} has status {status['status']}, not COMPLETED")
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    for record in metrics["records"]:
        for key, value in record.items():
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"{run_dir}: non-finite {key} in {record}")
    return status, metrics


def compare(a: dict, b: dict, metric: str) -> str:
    """``"a"`` or ``"b"`` (whichever mean is lower) or ``"tie"`` under the 2-std rule."""
    mean_a, mean_b = a[f"{metric}_mean"], b[f"{metric}_mean"]
    noise = math.hypot(a[f"{metric}_std"] or 0.0, b[f"{metric}_std"] or 0.0)
    if abs(mean_a - mean_b) <= TIE_FACTOR * noise:
        return "tie"
    return "a" if mean_a < mean_b else "b"


def _gate_configurations(
    metrics: dict, n_qubits: int = 4, n_pairs: int = 5000
) -> list[dict]:
    return [
        e
        for e in metrics["summary"]
        if e["circuit"] != "haar"
        and e["n_qubits"] == n_qubits
        and e["n_pairs"] == n_pairs
    ]


def pareto_front(configurations: list[dict], cost_key: str) -> list[dict]:
    """Configurations not beaten by any configuration of lower or equal cost.

    A configuration is beaten when another one with cost <= its cost has a lower
    expressibility beyond the tie rule.
    """
    front = []
    for candidate in configurations:
        beaten = any(
            other is not candidate
            and other[cost_key] <= candidate[cost_key]
            and compare(other, candidate, "expressibility") == "a"
            for other in configurations
        )
        if not beaten:
            front.append(candidate)
    return sorted(front, key=lambda e: (e[cost_key], e["expressibility_mean"]))


def cost_matched_agreement(configurations: list[dict], cost_key: str) -> dict:
    """Do equal-cost comparisons keep the sign of the L = 1 expressibility ordering?"""
    by_template: dict[str, dict] = {}
    for entry in configurations:
        by_template.setdefault(entry["circuit"], {})[entry["layers"]] = entry
    templates = sorted(by_template, key=lambda c: int(c) if c.isdigit() else c)
    agree, disagree, ties, l1_ties = 0, 0, 0, 0
    examples_disagree = []
    for i, a in enumerate(templates):
        for b in templates[i + 1 :]:
            l1 = compare(by_template[a][1], by_template[b][1], "expressibility")
            for entry_a in by_template[a].values():
                for entry_b in by_template[b].values():
                    if entry_a[cost_key] != entry_b[cost_key]:
                        continue
                    matched = compare(entry_a, entry_b, "expressibility")
                    if matched == "tie":
                        ties += 1
                    elif l1 == "tie":
                        l1_ties += 1
                    elif matched == l1:
                        agree += 1
                    else:
                        disagree += 1
                        examples_disagree.append(
                            {
                                "a": f"{a} L={entry_a['layers']}",
                                "b": f"{b} L={entry_b['layers']}",
                                cost_key: entry_a[cost_key],
                                "matched_winner": matched,
                                "l1_winner": l1,
                            }
                        )
    decided = agree + disagree
    fraction = agree / decided if decided else float("nan")
    verdict = (
        "survives cost matching"
        if fraction >= 0.8
        else "partially survives cost matching"
        if fraction >= 0.5
        else "does not survive cost matching"
    )
    return {
        "cost_key": cost_key,
        "agree": agree,
        "disagree": disagree,
        "matched_ties": ties,
        "l1_ties_excluded": l1_ties,
        "agreement_fraction": fraction,
        "verdict": verdict,
        "disagreement_examples": examples_disagree[:20],
    }


def twin_comparison(
    metrics: dict, layers_list=(1, 2, 3, 4, 5), n_pairs: int = 5000
) -> list[dict]:
    """C4: CRX versus its CRZ twin at every L, Expr and Ent, with the tie rule."""
    index = {
        (e["circuit"], e["n_qubits"], e["layers"], e["n_pairs"]): e
        for e in metrics["summary"]
    }
    rows = []
    for crz, crx in paper.TABLE_II_CRZ_CRX_PAIRS:
        for layers in layers_list:
            a, b = index[(crz, 4, layers, n_pairs)], index[(crx, 4, layers, n_pairs)]
            expr = compare(a, b, "expressibility")
            ent_gap = b["entangling_capability_mean"] - a["entangling_capability_mean"]
            ent_noise = math.hypot(
                a["entangling_capability_std"] or 0.0,
                b["entangling_capability_std"] or 0.0,
            )
            rows.append(
                {
                    "crz": crz,
                    "crx": crx,
                    "layers": layers,
                    "expr_crz": a["expressibility_mean"],
                    "expr_crx": b["expressibility_mean"],
                    "expr_winner": {"a": "CRZ", "b": "CRX", "tie": "tie"}[expr],
                    "ent_crz": a["entangling_capability_mean"],
                    "ent_crx": b["entangling_capability_mean"],
                    "ent_winner": "tie"
                    if abs(ent_gap) <= TIE_FACTOR * ent_noise
                    else ("CRX" if ent_gap > 0 else "CRZ"),
                }
            )
    return rows


def topology_comparison(metrics: dict, n_pairs: int = 5000) -> list[dict]:
    """C5: pairwise NN / CB / AA comparisons on Expr and Ent with the tie rule."""
    index = {e["circuit"]: e for e in metrics["summary"] if e["n_pairs"] == n_pairs}
    rows = []
    for a, b in (("aa", "nn"), ("cb", "nn"), ("aa", "cb")):
        ea, eb = index[a], index[b]
        ent_gap = ea["entangling_capability_mean"] - eb["entangling_capability_mean"]
        ent_noise = math.hypot(
            ea["entangling_capability_std"] or 0.0,
            eb["entangling_capability_std"] or 0.0,
        )
        rows.append(
            {
                "a": a,
                "b": b,
                "expr_a": ea["expressibility_mean"],
                "expr_b": eb["expressibility_mean"],
                "more_expressible": {"a": a, "b": b, "tie": "tie"}[
                    compare(ea, eb, "expressibility")
                ],
                "ent_a": ea["entangling_capability_mean"],
                "ent_b": eb["entangling_capability_mean"],
                "more_entangling": "tie"
                if abs(ent_gap) <= TIE_FACTOR * ent_noise
                else (a if ent_gap > 0 else b),
            }
        )
    return rows


def effective_dimension(circuit_id: str, n_qubits: int, layers: int, seed: int) -> int:
    """Rank of the quantum geometric tensor at one uniformly random parameter point.

    ``G_ij = Re(<d_i psi|d_j psi> - <d_i psi|psi><psi|d_j psi>)``; the subtraction
    removes the global-phase direction. Rank = eigenvalues above
    ``RANK_TOLERANCE`` times the largest.
    """
    circuit = build_circuit(circuit_id, n_qubits, layers)
    generator = torch.Generator().manual_seed(seed)
    theta = (
        torch.rand(circuit.n_parameters, generator=generator, dtype=torch.float64)
        * 2
        * math.pi
    )
    state = simulate(circuit, theta.unsqueeze(0))[0]

    def real_state(parameters):
        return torch.view_as_real(
            simulate(circuit, parameters.unsqueeze(0))[0]
        ).reshape(-1)

    real_jacobian = torch.autograd.functional.jacobian(real_state, theta)
    jacobian = torch.complex(real_jacobian[0::2], real_jacobian[1::2])  # (dim, P)
    overlap = state.conj() @ jacobian  # <psi|d_j psi>
    metric = (jacobian.conj().T @ jacobian - torch.outer(overlap.conj(), overlap)).real
    eigenvalues = torch.linalg.eigvalsh(metric)
    return int((eigenvalues > RANK_TOLERANCE * eigenvalues.max()).sum())


def c12_effective_dimensions(
    e2_metrics: dict, layers_list=(1, 2, 3), seeds=(0, 1, 2, 3, 4)
) -> dict:
    """C12: effective dimension of each CRX/CRZ twin, and its relation to the Expr gap."""
    index = {
        (e["circuit"], e["n_qubits"], e["layers"], e["n_pairs"]): e
        for e in e2_metrics["summary"]
    }
    rows = []
    for crz, crx in paper.TABLE_II_CRZ_CRX_PAIRS:
        for layers in layers_list:
            dims = {
                cid: [effective_dimension(cid, 4, layers, seed) for seed in seeds]
                for cid in (crz, crx)
            }
            rows.append(
                {
                    "crz": crz,
                    "crx": crx,
                    "layers": layers,
                    "n_parameters": build_circuit(crz, 4, layers).n_parameters,
                    "dim_crz": dims[crz],
                    "dim_crx": dims[crx],
                    "expr_gap_crz_minus_crx": index[(crz, 4, layers, 5000)][
                        "expressibility_mean"
                    ]
                    - index[(crx, 4, layers, 5000)]["expressibility_mean"],
                }
            )
    crz_never_larger = all(max(r["dim_crz"]) <= min(r["dim_crx"]) for r in rows)
    strictly_lower = any(max(r["dim_crz"]) < min(r["dim_crx"]) for r in rows)
    deficits = np.array([np.mean(r["dim_crx"]) - np.mean(r["dim_crz"]) for r in rows])
    gaps = np.array([r["expr_gap_crz_minus_crx"] for r in rows])
    correlation = (
        float(np.corrcoef(deficits, gaps)[0, 1]) if deficits.std() > 0 else float("nan")
    )
    return {
        "rows": rows,
        "max_dimension": 2 * 2**4 - 2,
        "crz_never_larger": crz_never_larger,
        "crz_strictly_lower_somewhere": strictly_lower,
        "supported": crz_never_larger and strictly_lower,
        "deficit_vs_expr_gap_pearson": correlation,
        "rank_tolerance": RANK_TOLERANCE,
        "seeds": list(seeds),
    }


def photonic_connectivity(p1_metrics: dict, layers_list=(2, 3, 4, 6, 8)) -> dict:
    """M1: butterfly versus brick MZI mesh at equal L (equal MZI count) for m = 8."""
    index = {
        (e["circuit"], e["n_modes"], e["n_photons"], e["layers"]): e
        for e in p1_metrics["summary"]
        if e["n_pairs"] == 5000
    }
    rows, supported = [], True
    for n_photons in (2, 3, 4):
        lo = index[("lo_haar", 8, n_photons, None)]
        for layers in layers_list:
            butterfly, brick = (
                index[("butterfly_mzi", 8, n_photons, layers)],
                index[("brick_mzi", 8, n_photons, layers)],
            )
            winner = {"a": "butterfly", "b": "brick", "tie": "tie"}[
                compare(butterfly, brick, "expressibility")
            ]
            both_at_ceiling = (
                compare(butterfly, lo, "expressibility") == "tie"
                and compare(brick, lo, "expressibility") == "tie"
            )
            ok = winner == "butterfly" or (winner == "tie" and both_at_ceiling)
            supported &= ok
            rows.append(
                {
                    "n_modes": 8,
                    "n_photons": n_photons,
                    "layers": layers,
                    "mzi_count": butterfly["n_two_mode_elements"],
                    "expr_butterfly": butterfly["expressibility_mean"],
                    "expr_brick": brick["expressibility_mean"],
                    "winner": winner,
                    "consistent_with_claim": ok,
                }
            )
    return {"rows": rows, "supported": supported}


def _elapsed_seconds(status: dict) -> float:
    start = datetime.fromisoformat(status["started_at"].replace("Z", "+00:00"))
    end = datetime.fromisoformat(status["completed_at"].replace("Z", "+00:00"))
    return (end - start).total_seconds()


def systems_table(runs: dict[str, dict]) -> list[dict]:
    """One row per run: role, provenance, scope, observed/expected records, timing.

    ``runs`` maps a label to ``{"path", "role", "hardware", "status", "metrics", "comparison_status"}``.
    """
    rows = []
    for label, run in runs.items():
        status, metrics = run["status"], run["metrics"]
        expected = status["candidate"]["n_instances"]
        observed = len(metrics["records"])
        rows.append(
            {
                "system": label,
                "role": run["role"],
                "provenance": "locally executed (this reproduction)",
                "scope": run["scope"],
                "run": Path(run["path"]).name,
                "records_observed": observed,
                "records_expected": expected,
                "seeds": sorted({r["seed"] for r in metrics["records"]}),
                "hardware": run["hardware"],
                "wall_clock_seconds": _elapsed_seconds(status),
                "comparison_status": run["comparison_status"],
            }
        )
    return rows
