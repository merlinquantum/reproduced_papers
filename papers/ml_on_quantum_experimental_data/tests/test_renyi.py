from __future__ import annotations

import numpy as np
import pytest
from lib import renyi


def _fixed_point_features(phase):
    return renyi.renyi2_features(renyi.subsystem_rdm(renyi.fixed_point(phase)[None]))[0]


def test_fixed_point_entropies():
    assert np.allclose(_fixed_point_features("trivial"), 0.0, atol=1e-10)
    topo = _fixed_point_features("topological")
    # Every single qubit of |0_L> is maximally mixed.
    assert np.allclose(topo[:4], 1.0)


def test_paper_weights_classify_fixed_points():
    topo, triv = _fixed_point_features("topological"), _fixed_point_features("trivial")
    assert topo @ renyi.W_ML + renyi.W0_ML > 0 > triv @ renyi.W_ML + renyi.W0_ML
    assert topo @ renyi.W_TEE + renyi.W0_TEE < 0 < triv @ renyi.W_TEE + renyi.W0_TEE


def test_mem_with_exact_response_recovers_noiseless_frequencies():
    rng = np.random.default_rng(0)
    rho = renyi.subsystem_rdm(renyi.fixed_point("topological")[None])[0]
    noisy = renyi.tomography_frequencies(rho, 10**9, 0.05, rng)
    clean = renyi.tomography_frequencies(rho, 10**9, 0.0, rng)
    assert (
        np.abs(renyi.apply_mem(noisy, renyi.readout_response(0.05)) - clean).max()
        < 1e-3
    )


def test_mle_returns_a_physical_state():
    rng = np.random.default_rng(1)
    rho = renyi.subsystem_rdm(
        renyi.random_states("topological", 1, rng, "single_first")
    )[0]
    estimate = renyi.mle_state(renyi.tomography_frequencies(rho, 2000, 0.0, rng))
    assert np.trace(estimate).real == pytest.approx(1.0)
    assert np.linalg.eigvalsh(estimate).min() > -1e-10


def test_layer_order_is_required_and_validated():
    with pytest.raises(ValueError):
        renyi.random_states("trivial", 1, np.random.default_rng(0), "unknown")


def test_paper_weights_work_on_single_first_ensemble():
    """The paper's printed ML weights classify the primary ensemble (ambiguity resolution)."""
    rng = np.random.default_rng(0)
    for label, phase in ((1, "topological"), (0, "trivial")):
        x = renyi.renyi2_features(
            renyi.subsystem_rdm(renyi.random_states(phase, 200, rng, "single_first"))
        )
        accuracy = np.mean(((x @ renyi.W_ML + renyi.W0_ML) > 0).astype(int) == label)
        assert accuracy > 0.9
