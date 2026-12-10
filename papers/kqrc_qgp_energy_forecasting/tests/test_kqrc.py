"""KQRC-RM simulator: gates, the repeated-measurement Markov structure, shot estimator."""

from __future__ import annotations

import itertools

import common  # noqa: F401  (puts the repository on sys.path)
import numpy as np
import pytest
import torch
from kqrc_qgp_energy_forecasting.lib import kqrc

PHI, SCALE = 0.3, np.pi


def _dense_stream_unitary(n: int, angle: float, intra: str) -> np.ndarray:
    """U_enc (and optional CNOT chain) built from dense matrices, independently of kqrc.py."""
    c, s = np.cos(angle / 2), np.sin(angle / 2)
    RX = np.array([[c, -1j * s], [-1j * s, c]])
    RZ = np.diag([np.exp(-0.5j * angle), np.exp(0.5j * angle)])
    RY = np.array([[c, -s], [s, c]])

    def layer(g):
        out = np.ones((1, 1))
        for _ in range(n):
            out = np.kron(out, g)
        return out

    def cnot(ctrl, tgt):
        U = np.zeros((2**n, 2**n))
        for i in range(2**n):
            bits = [(i >> (n - 1 - q)) & 1 for q in range(n)]
            if bits[ctrl]:
                bits[tgt] ^= 1
            U[sum(b << (n - 1 - q) for q, b in enumerate(bits)), i] = 1
        return U

    U = layer(RZ @ RX)
    for ctrl, tgt in kqrc.brickwork_pairs(n):
        U = cnot(ctrl, tgt) @ U
    U = layer(RY) @ U
    if intra == "cnot_chain":
        for q in range(n - 1):
            U = cnot(q, q + 1) @ U
    return U


@pytest.mark.parametrize("n,intra", [(2, "none"), (3, "none"), (4, "cnot_chain")])
def test_stream_unitary_matches_dense_construction(n, intra):
    unitary = kqrc.StreamUnitary(n, PHI, SCALE, intra, "cpu")
    x = 0.37
    bits = torch.as_tensor(
        [[(i >> (n - 1 - q)) & 1 for q in range(n)] for i in range(2**n)]
    )
    states = unitary.apply_to_basis(bits, torch.full((2**n,), x)).numpy()
    dense = _dense_stream_unitary(n, PHI + SCALE * x, intra)
    assert np.allclose(states.T, dense, atol=1e-12)


@pytest.mark.parametrize("coupling", ["chain", "none"])
def test_ancilla_repeated_measurement_equals_bitstring_markov_chain(coupling):
    """Literal Eqs. 1-8 with explicit ancillas == the classical Markov-chain propagation."""
    inputs = np.random.default_rng(0).random((4, 2))
    reference = kqrc.density_matrix_reference(inputs, 2, PHI, SCALE, coupling)
    exact = kqrc.exact_marginals(inputs, 2, PHI, SCALE, coupling, "before_measure")
    assert np.allclose(reference, exact, atol=1e-10)


@pytest.mark.parametrize("order", ["before_measure", "after_measure"])
def test_trajectory_estimator_converges_to_exact_marginals(order):
    inputs = np.random.default_rng(1).random((5, 2))
    exact = kqrc.exact_marginals(inputs, 2, PHI, SCALE, "chain", order)
    gen = torch.Generator().manual_seed(7)
    shots = 40000
    estimate = kqrc.TrajectoryReservoir(
        2, 2, PHI, SCALE, "chain", order, "none", shots, gen, "cpu", chunk=8192
    ).run(inputs)
    assert np.max(np.abs(estimate - exact)) < 5 * kqrc.log_shot_noise(shots)


def test_orders_differ_only_in_reported_outcomes():
    inputs = np.random.default_rng(2).random((3, 3))
    before = kqrc.exact_marginals(inputs, 2, PHI, SCALE, "chain", "before_measure")
    after = kqrc.exact_marginals(inputs, 2, PHI, SCALE, "chain", "after_measure")
    # Stream 0 is never an XOR target, so its outcomes agree in both orders.
    assert np.allclose(before[:, 0], after[:, 0])
    assert not np.allclose(before[:, 1:], after[:, 1:])


def test_trajectory_seeding_is_deterministic():
    inputs = np.random.default_rng(3).random((4, 3))

    def run(seed):
        gen = torch.Generator().manual_seed(seed)
        return kqrc.TrajectoryReservoir(
            3, 3, PHI, SCALE, "chain", "before_measure", "none", 256, gen, "cpu"
        ).run(inputs)

    assert np.array_equal(run(5), run(5))
    assert not np.array_equal(run(5), run(6))


def test_marginals_are_probabilities_and_shapes():
    inputs = np.random.default_rng(4).random((6, 3))
    gen = torch.Generator().manual_seed(0)
    out = kqrc.TrajectoryReservoir(
        3, 4, PHI, SCALE, "none", "before_measure", "none", 128, gen, "cpu"
    ).run(inputs)
    assert out.shape == (6, 3, 4)
    assert np.all((out >= 0) & (out <= 1))
    assert kqrc.reservoir_features(out).shape == (6, 12)
    assert kqrc.reservoir_features(out, [1]).shape == (6, 4)


def test_exact_marginals_rejects_large_systems():
    with pytest.raises(ValueError):
        kqrc.exact_marginals(np.zeros((1, 3)), 5, PHI, SCALE, "chain", "before_measure")


def test_cnot_permutation_matches_bit_rule():
    n = 3
    perm = kqrc._cnot_permutation(n, [(0, 2)])
    for i, bits in enumerate(itertools.product((0, 1), repeat=n)):
        expected = list(bits)
        expected[2] ^= expected[0]
        assert perm[i] == int("".join(map(str, expected)), 2)
