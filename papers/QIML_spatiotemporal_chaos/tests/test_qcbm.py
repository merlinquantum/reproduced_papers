"""QCBM simulator checks against an independent dense-matrix construction."""

from __future__ import annotations

import numpy as np
import torch
from lib.qcbm import born_probabilities, fit_qcbm_to_histogram


def _rot(axis: str, theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    if axis == "x":
        return np.array([[c, -1j * s], [-1j * s, c]])
    if axis == "y":
        return np.array([[c, -s], [s, c]])
    return np.array([[np.exp(-1j * theta / 2), 0], [0, np.exp(1j * theta / 2)]])


def _on_wire(gate: np.ndarray, wire: int, n: int) -> np.ndarray:
    # Wire 0 is the most significant bit (PennyLane ordering).
    ops = [np.eye(2)] * n
    ops[wire] = gate
    out = ops[0]
    for op in ops[1:]:
        out = np.kron(out, op)
    return out


def _cnot(control: int, target: int, n: int) -> np.ndarray:
    dim = 2**n
    matrix = np.zeros((dim, dim))
    for basis in range(dim):
        bits = [(basis >> (n - 1 - q)) & 1 for q in range(n)]
        if bits[control]:
            bits[target] ^= 1
        matrix[sum(b << (n - 1 - q) for q, b in enumerate(bits)), basis] = 1
    return matrix


def _dense_probs(params: np.ndarray, n: int, layers: int) -> np.ndarray:
    state = np.zeros(2**n, dtype=complex)
    state[0] = 1
    for layer in range(layers):
        base = layer * 3 * n
        for wire in range(n):
            state = _on_wire(_rot("y", params[base + wire]), wire, n) @ state
            state = _on_wire(_rot("z", params[base + n + wire]), wire, n) @ state
            state = _on_wire(_rot("x", params[base + 2 * n + wire]), wire, n) @ state
        for wire in range(n - 1):
            state = _cnot(wire, wire + 1, n) @ state
    return np.abs(state) ** 2


def test_statevector_matches_dense_construction():
    rng = np.random.default_rng(0)
    for n, layers in [(1, 2), (3, 2), (4, 3)]:
        params = rng.normal(size=3 * n * layers)
        ours = born_probabilities(torch.tensor(params), n, layers).numpy()
        np.testing.assert_allclose(ours, _dense_probs(params, n, layers), atol=1e-12)
        assert abs(ours.sum() - 1) < 1e-12


def test_basis_ordering_wire_zero_is_most_significant():
    # RY(pi) on wire 0 only flips the most significant bit: |0..0> -> |10..0>.
    n, params = 3, torch.zeros(9, dtype=torch.float64)
    params[0] = np.pi
    probs = born_probabilities(params, n, 1).numpy()
    # After the CNOT chain |100> -> |110> -> |111>.
    assert np.argmax(probs) == 0b111


def test_fit_reduces_loss_on_a_target_histogram():
    target = torch.softmax(torch.linspace(-2, 2, 16) ** 2 * -1, dim=0)
    _, history = fit_qcbm_to_histogram(
        target, 4, 2, epochs=60, lr=0.05, seed=0, log_every=1000, label="test"
    )
    assert history[-1] < 0.5 * history[0]
