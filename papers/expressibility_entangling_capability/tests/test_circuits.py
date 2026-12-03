"""Circuit transcription checks against Table I, footnote 3 and Fig. 5."""

from __future__ import annotations

from math import gcd

import numpy as np
import pytest
import torch
from lib.circuits import (
    FIG2_CIRCUIT_IDS,
    build_circuit,
)
from lib.statevector import simulate


def table_one(circuit_id: str, n: int, layers: int) -> tuple[int, int, int]:
    """(parameters, two-qubit gates, depth) from Table I of the paper."""
    g = n // gcd(n, 3)
    rows = {
        "1": (2 * n, 0, 2),
        "2": (2 * n, n - 1, n + 1),
        "3": (3 * n - 1, n - 1, n + 1),
        "4": (3 * n - 1, n - 1, n + 1),
        "5": (n * n + 3 * n, n * n - n, n * n - n + 4),
        "6": (n * n + 3 * n, n * n - n, n * n - n + 4),
        "7": (5 * n - 1, n - 1, 6),
        "8": (5 * n - 1, n - 1, 6),
        "9": (n, n - 1, n + 1),
        "11": (4 * n - 4, n - 1, 6),
        "12": (4 * n - 4, n - 1, 6),
        "13": (3 * n + g, n + g, 2 + n + g),
        "14": (3 * n + g, n + g, 2 + n + g),
        "15": (2 * n, n + g, 2 + n + g),
        "16": (3 * n - 1, n - 1, 4),
        "17": (3 * n - 1, n - 1, 4),
        "18": (3 * n, n, n + 2),
        "19": (3 * n, n, n + 2),
    }
    if circuit_id == "10":
        return n + n * layers, n * layers, 1 + (n + 1) * layers
    params, two_qubit, depth = rows[circuit_id]
    return params * layers, two_qubit * layers, depth * layers


@pytest.mark.parametrize("circuit_id", FIG2_CIRCUIT_IDS)
@pytest.mark.parametrize("n_qubits", [4, 6, 8])
@pytest.mark.parametrize("layers", [1, 2, 3])
def test_costs_match_table_one(circuit_id, n_qubits, layers):
    circuit = build_circuit(circuit_id, n_qubits, layers)
    expected = table_one(circuit_id, n_qubits, layers)
    observed = (circuit.n_parameters, circuit.n_two_qubit_gates, circuit.depth_drawn)
    assert observed == expected


def test_asap_depth_never_exceeds_drawn_depth():
    for circuit_id in FIG2_CIRCUIT_IDS:
        circuit = build_circuit(circuit_id, 4, 2)
        assert circuit.depth_asap <= circuit.depth_drawn


def test_circuits_3_and_16_are_equivalent():
    # Footnote 3: the CRZ gates commute, so circuit 16 is circuit 3 with its
    # ladder reordered. Parameter order: 8 rotations, then the CRZ angles in
    # gate order, (3->2, 2->1, 1->0) for circuit 3 and (1->0, 3->2, 2->1) for 16.
    circuit_3 = build_circuit("3", 4, 1)
    circuit_16 = build_circuit("16", 4, 1)
    generator = torch.Generator().manual_seed(3)
    parameters_3 = (
        2 * torch.pi * torch.rand((64, 11), generator=generator, dtype=torch.float64)
    )
    parameters_16 = parameters_3[:, [0, 1, 2, 3, 4, 5, 6, 7, 10, 8, 9]]
    states_3 = simulate(circuit_3, parameters_3)
    states_16 = simulate(circuit_16, parameters_16)
    assert torch.allclose(states_3, states_16, atol=1e-12)


@pytest.mark.parametrize("configuration", ["nn", "cb", "aa"])
def test_fig5_configurations_share_gate_budget(configuration):
    circuit = build_circuit(configuration, 4, 1)
    assert circuit.n_parameters == 20
    assert circuit.n_two_qubit_gates == 12
    assert {gate.name for gate in circuit.gates if len(gate.wires) == 2} == {"crx"}


def test_circuit_block_wiring_matches_fig2_at_four_qubits():
    circuit = build_circuit("13", 4, 1)
    controlled = [gate.wires for gate in circuit.gates if len(gate.wires) == 2]
    assert controlled == [
        (3, 0),
        (2, 3),
        (1, 2),
        (0, 1),
        (3, 2),
        (0, 3),
        (1, 0),
        (2, 1),
    ]


def test_unknown_circuit_fails_clearly():
    with pytest.raises(ValueError, match="Unknown circuit id"):
        build_circuit("20", 4, 1)


def test_single_qubit_circuits_have_expected_parameters():
    assert build_circuit("idle", 1, 1).n_parameters == 0
    assert build_circuit("a", 1, 1).n_parameters == 1
    assert build_circuit("b", 1, 1).n_parameters == 2
    assert np.isclose(
        simulate(build_circuit("idle", 1, 1), torch.zeros((1, 0), dtype=torch.float64))[
            0, 0
        ].item(),
        1.0,
    )
