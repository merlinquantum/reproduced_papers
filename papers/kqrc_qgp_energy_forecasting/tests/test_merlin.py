"""MerLin adaptations (Phase 4): photonic feedforward reservoir (PKQRC) and photonic QGP."""

from __future__ import annotations

import math

import common  # noqa: F401  (puts the repository on sys.path)
import merlin as ml
import numpy as np
import pytest
import torch
from kqrc_qgp_energy_forecasting.lib import experiments, kqrc_merlin, qgp_merlin


def test_spread_input_state_requires_two_photons():
    assert kqrc_merlin.spread_input_state(6, 3) == [1, 0, 1, 0, 1, 0]
    with pytest.raises(ValueError):
        kqrc_merlin.spread_input_state(6, 1)
    with pytest.raises(ValueError):
        kqrc_merlin.spread_input_state(2, 3)


@pytest.fixture(scope="module")
def stream():
    return kqrc_merlin.FeedforwardReservoirLayer(4, 2, mesh_seed=7, device="cpu")


def test_reservoir_layer_uses_fock_pnr_and_frozen_meshes(stream):
    assert (
        stream.layer.computation_process.computation_space == ml.ComputationSpace.FOCK
    )
    assert stream.patterns.shape == (
        math.comb(4 + 2 - 1, 2),
        4,
    )  # bunched outcomes kept
    assert (stream.patterns.max(1).values == 2).any()
    assert not any(p.requires_grad for p in stream.layer.parameters())
    assert stream.patterns[stream.initial_index].tolist() == [1.0, 0.0, 1.0, 0.0]


def test_transition_tables_are_stochastic_and_depend_on_every_input(stream):
    angles = torch.tensor([0.3, 1.1, 2.0], dtype=torch.float64)
    P = stream.transition_tables(angles, 3)
    K = stream.patterns.shape[0]
    assert P.shape == (3, K, 3, K)
    assert torch.allclose(P.sum(-1), torch.ones(3, K, 3, dtype=torch.float64))
    assert not torch.allclose(P[0], P[1])  # data input
    assert not torch.allclose(P[0, 0], P[0, 5])  # feedforward of previous outcome
    assert not torch.allclose(P[0, :, 0], P[0, :, 2])  # coupling phase


def test_trajectories_converge_to_exact_markov_propagation(stream):
    x = np.array([[0.1], [0.7], [0.4], [0.9]])
    gen = torch.Generator().manual_seed(0)
    reservoir = kqrc_merlin.FeedforwardPhotonicReservoir(
        1, 4, 2, 0.2, math.pi, "none", 20000, gen, mesh_seed=7, device="cpu"
    )
    sampled = reservoir.run(x)[:, 0, :]
    exact = kqrc_merlin.exact_single_stream_marginals(
        reservoir.stream, 0.2 + math.pi * torch.as_tensor(x[:, 0])
    ).numpy()
    # per-mode count / n has variance <= 1 / 4 per shot (bounded in [0, 1])
    assert np.max(np.abs(sampled - exact)) < 5 * 0.5 / math.sqrt(20000)


def test_reservoir_seeding_is_deterministic():
    x = np.random.default_rng(0).random((5, 3))

    def run(seed):
        gen = torch.Generator().manual_seed(seed)
        return kqrc_merlin.FeedforwardPhotonicReservoir(
            3, 4, 2, 0.0, math.pi, "chain", 128, gen, mesh_seed=3, device="cpu"
        ).run(x)

    assert np.array_equal(run(1), run(1))
    assert not np.array_equal(run(1), run(2))
    assert run(1).shape == (5, 3, 4)


def test_config_values_reach_the_photonic_reservoir():
    class Window:
        start, origin = 0, 5

    params = {
        "pkqrc": {
            "n_modes": 6,
            "n_photons": 3,
            "angle_scale": math.pi,
            "coupling": "chain",
            "shots": 16,
        }
    }
    scaled = np.random.default_rng(1).random((8, 2))
    marg = experiments._pkqrc_marginals(
        scaled, Window, params, 0.0, ("B", 0, 0, 0.0), 42, "cpu"
    )
    assert marg.shape == (8, 2, 6)
    assert np.isnan(marg[6:]).all() and np.isfinite(marg[:6]).all()
    assert np.allclose(np.nansum(marg[:6], axis=2), 1.0)  # photon number conserved


@pytest.fixture(scope="module")
def photonic_kernel():
    return qgp_merlin.PhotonicProjectedKernel(
        5, 3, math.pi, torch.Generator().manual_seed(0)
    )


def test_photonic_rdms_are_density_matrices(photonic_kernel):
    X = torch.as_tensor(np.random.default_rng(2).random((4, 5)))
    psi = photonic_kernel.amplitudes(X)
    assert psi.is_complex()
    assert torch.allclose(psi.abs().pow(2).sum(1), torch.ones(4, dtype=torch.float64))
    rho = photonic_kernel.rdms(X)
    assert rho.shape[1] == 4  # adjacent pairs of 5 modes
    trace = torch.diagonal(rho, dim1=-2, dim2=-1).sum(-1).real
    assert torch.allclose(trace, torch.ones_like(trace))
    assert torch.allclose(rho, rho.conj().transpose(-1, -2))
    assert torch.linalg.eigvalsh(rho).min() > -1e-10


def test_photonic_kernel_is_psd_and_invariant_to_trainable_phases(photonic_kernel):
    X = torch.as_tensor(np.random.default_rng(3).random((6, 5)))
    r = photonic_kernel.rdms(X)
    K = qgp_merlin.projected_kernel(r, r)
    assert torch.allclose(K, K.T) and torch.linalg.eigvalsh(K).min() > -1e-10
    assert torch.all(K.diagonal() <= 1 + 1e-10)
    nll = (K.sum() ** 2).real
    grads = torch.autograd.grad(nll, list(photonic_kernel.layer.parameters()))
    assert max(float(g.abs().max()) for g in grads) < 1e-8
    other = qgp_merlin.PhotonicProjectedKernel(
        5, 3, math.pi, torch.Generator().manual_seed(99)
    )
    r2 = other.rdms(X)
    assert torch.allclose(K, qgp_merlin.projected_kernel(r2, r2), atol=1e-10)
    assert not torch.allclose(K, torch.ones_like(K))  # the data are not ignored


def test_both_photonic_qgp_encodings_affect_the_output(photonic_kernel):
    """A single-mode shift must act in either copy; a uniform shift is a global phase."""
    x = torch.as_tensor(np.random.default_rng(4).random((1, 5)))
    one_mode = x.clone()
    one_mode[0, 1] += 0.3
    with torch.no_grad():
        base = photonic_kernel.layer(torch.cat([x, x], -1)).abs() ** 2
        first = photonic_kernel.layer(torch.cat([one_mode, x], -1)).abs() ** 2
        second = photonic_kernel.layer(torch.cat([x, one_mode], -1)).abs() ** 2
        uniform = photonic_kernel.layer(torch.cat([x + 0.3, x], -1)).abs() ** 2
    assert not torch.allclose(base, first)
    assert not torch.allclose(base, second)
    assert torch.allclose(base, uniform, atol=1e-12)
