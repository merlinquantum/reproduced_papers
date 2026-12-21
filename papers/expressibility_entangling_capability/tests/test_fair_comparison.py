"""Phase 05 comparison logic: tie rule, Pareto front, cost matching, effective dimension."""

from __future__ import annotations

from lib import fair_comparison as fc


def _entry(circuit, layers, gates, expr, std=0.001):
    return {
        "circuit": circuit,
        "layers": layers,
        "n_two_qubit_gates": gates,
        "n_parameters": 2 * gates,
        "expressibility_mean": expr,
        "expressibility_std": std,
    }


def test_tie_rule_uses_two_combined_std():
    a, b = _entry("1", 1, 3, 0.100, 0.01), _entry("2", 1, 3, 0.125, 0.01)
    assert fc.compare(a, b, "expressibility") == "tie"  # 0.025 <= 2 * 0.0141
    b["expressibility_mean"] = 0.130
    assert fc.compare(a, b, "expressibility") == "a"
    assert fc.compare(b, a, "expressibility") == "b"


def test_pareto_front_drops_configurations_beaten_at_lower_cost():
    configurations = [
        _entry("A", 1, 3, 0.50),
        _entry("B", 1, 3, 0.20),
        _entry("A", 2, 6, 0.10),
        _entry("B", 2, 6, 0.30),  # beaten by B L1 (cheaper and better)
    ]
    front = fc.pareto_front(configurations, "n_two_qubit_gates")
    assert [(e["circuit"], e["layers"]) for e in front] == [("B", 1), ("A", 2)]


def test_cost_matched_agreement_counts_sign_flips_against_l1_ordering():
    configurations = [
        _entry("1", 1, 3, 0.50),
        _entry("2", 1, 3, 0.20),  # L1: template 2 better
        _entry("1", 2, 6, 0.05),
        _entry("2", 2, 6, 0.10),  # at 6 gates: template 1 better (disagrees)
    ]
    result = fc.cost_matched_agreement(configurations, "n_two_qubit_gates")
    assert (result["agree"], result["disagree"], result["matched_ties"]) == (1, 1, 0)
    assert result["agreement_fraction"] == 0.5


def test_effective_dimension_of_product_circuit_is_two_per_qubit():
    # Circuit 1 (RX, RZ on every qubit) reaches the product of four Bloch spheres.
    assert fc.effective_dimension("1", 4, 1, seed=0) == 8


def test_crz_twin_has_lower_effective_dimension_at_l1():
    assert fc.effective_dimension("5", 4, 1, seed=0) < fc.effective_dimension(
        "6", 4, 1, seed=0
    )
    assert fc.effective_dimension("6", 4, 1, seed=0) <= 30
