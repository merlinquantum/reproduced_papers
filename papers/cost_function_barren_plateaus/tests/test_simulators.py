"""Statevector and MPS backends must agree; the MPS is the only route past ~20 qubits."""

from __future__ import annotations

import common  # noqa: F401  (puts the paper package on sys.path)
import numpy as np
import pytest
from cost_function_barren_plateaus.lib.ansatz import (
    ala_layout,
    apply_ryc,
    haar_unitary,
    ryc_operations,
)
from cost_function_barren_plateaus.lib.simulators import (
    MPSSimulator,
    StatevectorSimulator,
    resolve_backend,
)


def _haar_ala_pair(n_qubits, n_layers, seed):
    rng = np.random.default_rng(seed)
    dense, mps = StatevectorSimulator([0] * n_qubits), MPSSimulator([0] * n_qubits)
    for starts in ala_layout(n_qubits, n_layers):
        for start in starts:
            unitary = haar_unitary(4, rng)
            dense.apply_two(unitary, start)
            mps.apply_two(unitary, start)
    return dense, mps


@pytest.mark.parametrize("n_qubits,n_layers", [(4, 1), (6, 3), (8, 4)])
def test_mps_matches_statevector_on_haar_ala(n_qubits, n_layers):
    dense, mps = _haar_ala_pair(n_qubits, n_layers, seed=n_qubits + n_layers)
    assert abs(dense.zero_amplitude() - mps.zero_amplitude()) < 1e-12
    np.testing.assert_allclose(
        dense.zero_probabilities(), mps.zero_probabilities(), atol=1e-12
    )
    counted = list(range(1, n_qubits))
    np.testing.assert_allclose(
        dense.zero_count_distribution(counted),
        mps.zero_count_distribution(counted),
        atol=1e-12,
    )


def test_mps_matches_statevector_on_ryc_ansatz_from_basis_input():
    rng = np.random.default_rng(3)
    n_qubits, n_layers = 9, 3
    operations = ryc_operations(n_qubits, n_layers)
    parameters = rng.uniform(0, 2 * np.pi, sum(op.kind == "ry" for op in operations))
    bits = [1, 1, 1, 0, 0, 0, 0, 0, 0]
    dense, mps = StatevectorSimulator(bits, np.float64), MPSSimulator(bits, np.float64)
    apply_ryc(dense, operations, parameters)
    apply_ryc(mps, operations, parameters)
    counted = list(range(1, n_qubits))
    np.testing.assert_allclose(
        dense.zero_count_distribution(counted),
        mps.zero_count_distribution(counted),
        atol=1e-12,
    )
    assert mps.max_bond_dimension <= 2**n_layers


def test_two_layer_ryc_mps_bond_dimension_stays_at_most_four():
    rng = np.random.default_rng(4)
    n_qubits = 41
    operations = ryc_operations(n_qubits, 2)
    parameters = rng.uniform(0, 2 * np.pi, sum(op.kind == "ry" for op in operations))
    mps = MPSSimulator([0] * n_qubits, np.float64)
    apply_ryc(mps, operations, parameters)
    assert mps.max_bond_dimension <= 4


def test_zero_count_distribution_is_normalised_and_matches_marginals():
    dense, _ = _haar_ala_pair(6, 2, seed=11)
    distribution = dense.zero_count_distribution(range(6))
    assert distribution.sum() == pytest.approx(1.0, abs=1e-12)
    expected_zero_count = distribution @ np.arange(7)
    assert expected_zero_count == pytest.approx(
        dense.zero_probabilities().sum(), abs=1e-12
    )


def test_resolve_backend_rejects_unknown_names():
    assert resolve_backend("auto", 10, 12) == "statevector"
    assert resolve_backend("auto", 13, 12) == "mps"
    with pytest.raises(ValueError):
        resolve_backend("gpu", 10, 12)
