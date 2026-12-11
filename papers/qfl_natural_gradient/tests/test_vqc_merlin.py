"""Focused tests of the MerLin photonic adaptation (lib/vqc_merlin.py)."""

import math

import torch
from lib.vqc_merlin import MerlinVQC


def _model(**kwargs):
    defaults = {
        "n_modes": 6,
        "n_photons": 3,
        "num_classes": 2,
        "readout_scale": 3.0,
        "dtype": torch.float64,
        "device": "cpu",
    }
    defaults.update(kwargs)
    return MerlinVQC(**defaults)


def test_shapes_and_unbunched_space():
    model = _model()
    assert model.output_size == math.comb(6, 3)  # UNBUNCHED: C(modes, photons)
    theta = model.initial_parameters(
        "uniform_2pi", 0.1, torch.Generator().manual_seed(0)
    )
    assert theta.shape == (model.num_parameters,)
    logits, _ = model.forward(theta, torch.rand(5, 6, dtype=torch.float64))
    assert logits.shape == (5, 2)
    assert model.input_state.count(1) == 3


def test_requires_two_photons():
    try:
        _model(n_photons=1)
    except ValueError as error:
        assert "two photons" in str(error)
    else:
        raise AssertionError("single-photon adaptation must be refused")


def test_gradient_flows_to_theta():
    model = _model()
    theta = model.initial_parameters(
        "uniform_2pi", 0.1, torch.Generator().manual_seed(1)
    )
    theta.requires_grad_(True)
    logits, _ = model.forward(theta, torch.rand(8, 6, dtype=torch.float64))
    torch.nn.functional.cross_entropy(
        logits, torch.zeros(8, dtype=torch.long)
    ).backward()
    assert theta.grad is not None and float(theta.grad.abs().max()) > 0


def test_qgt_matches_finite_difference_fidelity_hessian():
    # g_ij = -1/2 d^2/d theta_i d theta_j |<psi(theta)|psi(theta')>|^2 at theta' = theta.
    model = _model()
    theta = model.initial_parameters(
        "uniform_2pi", 0.1, torch.Generator().manual_seed(2)
    )
    features = torch.rand(1, 6, dtype=torch.float64)
    analytic = model.metric_blocks((theta, features), 1.0)

    def fidelity(shifted):
        a = model._amplitudes(theta, features)[0]
        b = model._amplitudes(shifted, features)[0]
        return float(torch.vdot(a, b).abs() ** 2)

    i, j, step = 2, 7, 1e-4

    def value(di, dj):
        shifted = theta.clone()
        shifted[i] += di
        shifted[j] += dj
        return fidelity(shifted)

    hessian = (
        value(step, step)
        - value(step, -step)
        - value(-step, step)
        + value(-step, -step)
    ) / (4 * step**2)
    assert abs(-0.5 * hessian - float(analytic[i, j])) < 1e-6
    assert torch.allclose(analytic, analytic.T, atol=1e-12)
    assert (
        float(torch.linalg.eigvalsh(analytic).min()) > -1e-10
    )  # positive semidefinite


def test_metric_subsampling_is_seeded():
    a = _model(metric_batch_size=4, metric_seed=3)
    b = _model(metric_batch_size=4, metric_seed=3)
    theta = a.initial_parameters("uniform_2pi", 0.1, torch.Generator().manual_seed(4))
    features = torch.rand(16, 6, dtype=torch.float64)
    assert torch.allclose(
        a.metric_blocks((theta, features), 1.0), b.metric_blocks((theta, features), 1.0)
    )


def test_natural_gradient_solves_damped_system():
    model = _model()
    metric = torch.diag(torch.tensor([1.0, 2.0, 0.0], dtype=torch.float64))
    gradient = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64)
    solved = model.natural_gradient(gradient, metric, 0.5)
    assert torch.allclose(
        solved, torch.tensor([1 / 1.5, 1 / 2.5, 1 / 0.5], dtype=torch.float64)
    )
