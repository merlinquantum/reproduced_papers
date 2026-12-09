"""Phase 5 classical controls: stochastic binary reservoir (SBR) and moving-average forecaster."""

from __future__ import annotations

import itertools
import math

import common  # noqa: F401  (puts the repository on sys.path)
import numpy as np
import pytest
import torch
from kqrc_qgp_energy_forecasting.lib import controls_classical, experiments


def _sbr(
    n_streams=2, n_units=4, gain=1.0, coupling="chain", shots=256, seed=0, gen_seed=0
):
    return controls_classical.StochasticBinaryReservoir(
        n_streams,
        n_units,
        gain,
        coupling,
        shots,
        np.random.default_rng(seed),
        torch.Generator().manual_seed(gen_seed),
        "cpu",
    )


def test_sbr_shapes_probabilities_and_seeding():
    x = np.random.default_rng(1).random((6, 2))
    a = _sbr().run(x)
    assert a.shape == (6, 2, 4) and a.min() >= 0 and a.max() <= 1
    assert np.array_equal(a, _sbr().run(x))  # same weights and shots
    assert not np.array_equal(a, _sbr(gen_seed=1).run(x))  # shots differ
    assert not np.array_equal(a, _sbr(seed=1).run(x))  # weights differ


def test_sbr_inputs_gain_and_coupling_all_act():
    x = np.random.default_rng(2).random((6, 3))
    base = _sbr(n_streams=3, shots=4000).run(x)
    assert not np.allclose(
        base, _sbr(n_streams=3, shots=4000, gain=3.0).run(x), atol=0.02
    )
    assert not np.allclose(
        base, _sbr(n_streams=3, shots=4000, coupling="none").run(x), atol=1e-3
    )
    assert not np.allclose(
        base[:, 0], base[:, 1], atol=0.02
    )  # different inputs per stream


def test_sbr_trajectories_converge_to_exact_markov_chain():
    """One uncoupled stream of 3 units: 8 bit patterns, exact transition products."""
    res = _sbr(n_streams=1, n_units=3, gain=2.0, coupling="none", shots=40000)
    x = np.array([[0.2], [0.9], [0.5]])
    sampled = res.run(x)[:, 0, :]
    W, u, c = (t.numpy() for t in (res.W, res.u, res.c))
    states = np.array(list(itertools.product([0, 1], repeat=3)), dtype=float)
    dist = np.zeros(8)
    dist[0] = 1.0  # all zeros
    for t in range(3):
        p = 1 / (1 + np.exp(-2.0 * (states @ W.T + u * x[t, 0] + c)))  # (8, 3)
        T = np.prod(
            np.where(states[None, :, :] == 1, p[:, None, :], 1 - p[:, None, :]), axis=2
        )
        dist = dist @ T
        exact = dist @ states
        assert np.max(np.abs(sampled[t] - exact)) < 5 * 0.5 / math.sqrt(40000)


def test_config_values_reach_the_sbr():
    class Window:
        start, origin = 0, 5

    params = {"sbr": {"n_units": 15, "coupling": "chain", "shots": 16}}
    scaled = np.random.default_rng(3).random((8, 3))
    marg = experiments._sbr_marginals(
        scaled, Window, params, 1.0, ("B", 0, 2, 1.0), 42, "cpu"
    )
    assert marg.shape == (8, 3, 15)
    assert np.isnan(marg[6:]).all() and np.isfinite(marg[:6]).all()


def test_moving_average_selects_on_training_hours_only():
    # Alternating 0/1 series: L = 2 gives a constant 0.5 (error 0.5); L = 1 errs by 1 at odd h.
    series = np.array([0.0, 1.0] * 10)
    fit = controls_classical.moving_average_forecast(series, 0, 14, 5, [1, 2, 3, 5])
    assert fit["selected"]["window_length"] == 2
    assert np.allclose(fit["predictions"], 0.5)
    corrupted = series.copy()
    corrupted[15:] = 99.0  # forecast hours must not matter
    again = controls_classical.moving_average_forecast(
        corrupted, 0, 14, 5, [1, 2, 3, 5]
    )
    assert again["selected"] == fit["selected"]
    assert again["selection_mae"] == fit["selection_mae"]
    assert np.array_equal(again["predictions"], fit["predictions"])


def test_moving_average_with_length_one_is_persistence():
    series = np.random.default_rng(4).random(20)
    fit = controls_classical.moving_average_forecast(series, 0, 14, 5, [1])
    assert np.allclose(fit["predictions"], series[14])


def test_moving_average_requires_a_usable_length():
    with pytest.raises(ValueError):
        controls_classical.moving_average_forecast(np.zeros(6), 0, 5, 5, [3])
