"""Tests for the E11 trainable VQC."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from common import PROJECT_DIR  # noqa: F401
from learning_beyond_mnls.lib import data, quantum, vqc


def _model(encoding="ternary", n=3, depth=2, init="uniform", seed=0, device="cpu"):
    return vqc.HardwareEfficientVQC(
        n, depth, encoding, "Z0", init, 0.1, torch.Generator().manual_seed(seed), device
    )


def test_unitary_is_unitary():
    W = _model().unitary().detach().numpy()
    assert np.max(np.abs(W.conj().T @ W - np.eye(8))) < 1e-12


def test_cnot_ladder_matches_explicit_gates():
    n = 3
    perm = vqc._cnot_ladder_permutation(n)

    def cnot(control, target):
        N = 2**n
        U = np.zeros((N, N))
        for i in range(N):
            bit = (i >> (n - 1 - control)) & 1
            U[i ^ (bit << (n - 1 - target)), i] = 1
        return U

    ladder = cnot(1, 2) @ cnot(0, 1)
    explicit = np.zeros((8, 8))
    explicit[perm, np.arange(8)] = 1
    assert np.array_equal(ladder, explicit)


@pytest.mark.parametrize("encoding", ["ternary", "pauli"])
def test_forward_matches_direct_circuit_and_coefficients(encoding):
    model = _model(encoding=encoding)
    x = np.random.default_rng(0).uniform(0, 2 * np.pi, 20)
    forward = model(torch.as_tensor(x)).detach().numpy()
    W = model.unitary().detach().numpy()
    N = 8
    direct = quantum.evaluate_circuit(
        x,
        np.full(N, 1 / math.sqrt(N), dtype=complex),
        quantum.encoding_eigenvalues(encoding, 3),
        W,
        quantum.observable(3, "Z0"),
    )
    assert np.max(np.abs(forward - direct)) < 1e-12
    frequencies, coefficients = model.fourier_coefficients()
    assert (
        np.max(
            np.abs(
                forward - quantum.evaluate_fourier_series(frequencies, coefficients, x)
            )
        )
        < 1e-10
    )


def test_real_feature_weights_match_model_predictions():
    model = _model(encoding="ternary", n=3)
    frequencies, coefficients = model.fourier_coefficients()
    omegas = data.integer_spectrum(1, p=13)
    beta = quantum.real_feature_weights(frequencies, coefficients, omegas, False)
    X = np.random.default_rng(1).uniform(0, 2 * np.pi, (15, 1))
    assert np.allclose(
        data.fourier_features(X, omegas) @ beta,
        model(torch.as_tensor(X[:, 0])).detach().numpy(),
        atol=1e-10,
    )


def test_gradients_flow_and_seeding_is_deterministic():
    a, b = _model(seed=5), _model(seed=5)
    assert torch.equal(a.theta, b.theta)
    loss = a(torch.linspace(0, 6, 7, dtype=torch.float64)).pow(2).sum()
    loss.backward()
    assert a.theta.grad is not None and torch.count_nonzero(a.theta.grad) > 0
    assert a.n_parameters() == 2 * 3 * 2


def test_small_init_is_near_the_bare_cnot_ladders():
    model = _model(init="small", depth=3)
    W = model.unitary().detach().numpy()
    with torch.no_grad():
        model.theta.zero_()
    W0 = model.unitary().detach().numpy()
    assert np.linalg.norm(W - W0, 2) < 1.0
    uniform = _model(init="uniform", depth=3).unitary().detach().numpy()
    assert np.linalg.norm(W - W0, 2) < np.linalg.norm(uniform - W0, 2)


def test_training_reduces_loss():
    model = _model(encoding="ternary", n=2, depth=2, seed=1)
    X = torch.as_tensor(np.random.default_rng(2).uniform(0, 2 * np.pi, 3))
    y = torch.as_tensor([0.3, -0.2, 0.1], dtype=torch.float64)
    with torch.no_grad():
        start = float(torch.mean((model(X) - y) ** 2))
    fit = vqc.train_vqc(model, X, y, "adam", 0.05, 300, 1e-10, 100, "test")
    assert fit["train_mse"] < start


def test_model_follows_device_argument():
    model = _model(device="cpu")
    assert model.theta.device.type == "cpu"
    if torch.cuda.is_available():
        gpu_model = _model(device="cuda:0")
        assert gpu_model.theta.device.type == "cuda"
        out = gpu_model(torch.linspace(0, 1, 4, dtype=torch.float64, device="cuda:0"))
        assert out.device.type == "cuda"
