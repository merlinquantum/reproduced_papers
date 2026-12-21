"""Numerical checks of the paper's closed forms and of the exact gradient estimators."""

from __future__ import annotations

import common  # noqa: F401  (puts the paper package on sys.path)
import numpy as np
import pytest
from cost_function_barren_plateaus.lib import bounds, warmup
from cost_function_barren_plateaus.lib.ansatz import select_target_block
from cost_function_barren_plateaus.lib.autoencoder import (
    AutoencoderModel,
    parameter_shift_cost_gradients,
)
from cost_function_barren_plateaus.lib.data import autoencoder_ensemble
from cost_function_barren_plateaus.lib.gradient_sampling import haar_ala_gradient_pair


@pytest.mark.parametrize("n_qubits", [2, 5])
def test_warmup_monte_carlo_matches_closed_forms(n_qubits):
    rng = np.random.default_rng(0)
    thetas = warmup.sample_uniform_angles(200_000, n_qubits, rng)
    global_gradients = -warmup.parameter_shift_gradient(
        warmup.global_fidelity, thetas, 0
    )
    local_gradients = warmup.parameter_shift_gradient(warmup.local_cost, thetas, 0)
    assert np.var(global_gradients) == pytest.approx(
        bounds.warmup_global_gradient_variance(n_qubits), rel=0.03
    )
    assert np.var(local_gradients) == pytest.approx(
        bounds.warmup_local_gradient_variance(n_qubits), rel=0.03
    )


def test_warmup_landscape_slice_global_narrows_local_is_n_independent():
    theta = np.array([0.8])
    global_4, local_4 = warmup.landscape_slice(4, theta, theta)
    global_24, local_24 = warmup.landscape_slice(24, theta, theta)
    assert global_24[0] > global_4[0]
    assert local_24[0] == pytest.approx(local_4[0])


def test_parameter_shift_matches_finite_differences_on_autoencoder():
    model = AutoencoderModel(1, 4, 2, autoencoder_ensemble(1, 4), "statevector")
    rng = np.random.default_rng(1)
    theta = rng.uniform(0, 2 * np.pi, model.n_parameters)
    index, step = 7, 1e-6
    shifted = parameter_shift_cost_gradients(model, theta, index)
    plus, minus = theta.copy(), theta.copy()
    plus[index] += step
    minus[index] -= step
    costs_plus, costs_minus = model.exact_costs(plus), model.exact_costs(minus)
    for cost in ("global", "local"):
        finite_difference = (costs_plus[cost] - costs_minus[cost]) / (2 * step)
        assert shifted[cost] == pytest.approx(finite_difference, abs=1e-7)


def test_single_layer_haar_local_variance_matches_supplementary_note5():
    rng = np.random.default_rng(2)
    n_qubits = 6
    target = select_target_block(n_qubits, 1, "first", "middle")
    gradients = np.array(
        [
            haar_ala_gradient_pair(n_qubits, 1, target, "statevector", rng)
            for _ in range(6000)
        ]
    )
    sampled = np.var(gradients[:, 1], ddof=1)
    assert sampled == pytest.approx(
        bounds.single_layer_local_variance(n_qubits), rel=0.1
    )
    # Proposition 2: zero mean (within 5 standard errors).
    for column in range(2):
        standard_error = gradients[:, column].std(ddof=1) / np.sqrt(len(gradients))
        assert abs(gradients[:, column].mean()) < 5 * standard_error


def test_theorem_bounds_are_ordered_as_stated():
    target = select_target_block(8, 2, "last", "middle")
    assert bounds.theorem2_local_lower_bound(8, 2, target) > 0
    assert bounds.theorem1_global_upper_bound(
        12, 2, 2
    ) < bounds.theorem1_global_upper_bound(8, 2, 2)
    assert bounds.theorem2_local_lower_bound(
        8, 1, select_target_block(8, 1, "first", "middle")
    ) < bounds.single_layer_local_variance(8)


def test_narrow_gorge_bounds_reject_invalid_deltas():
    with pytest.raises(ValueError):
        bounds.narrow_gorge_local_lower_bound(4, 0.3)
    with pytest.raises(ValueError):
        bounds.narrow_gorge_global_upper_bound(4, 1.0)
