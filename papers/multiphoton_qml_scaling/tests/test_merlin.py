"""MerLin adaptation of the metric-learning embedding (Phase 04)."""

from __future__ import annotations

import itertools
import math

import common  # noqa: F401  (sys.path setup)
import merlin as ml
import perceval as pcvl
import pytest
import torch
import torch.nn.functional as F
from multiphoton_qml_scaling.lib.metric_learning import QuantumMetricModel
from multiphoton_qml_scaling.lib.metric_learning_merlin import (
    MerlinMetricModel,
    build_circuit,
)


def leading_ones(n_photons: int) -> tuple[int, ...]:
    return tuple([1] * n_photons + [0] * (6 - n_photons))


def seeded_pair(n_photons: int, seed: int, indistinguishability=None):
    torch.manual_seed(seed)
    reference = QuantumMetricModel("simulation", leading_ones(n_photons), None, False)
    torch.manual_seed(seed)
    merlin_model = MerlinMetricModel(leading_ones(n_photons), indistinguishability)
    return reference, merlin_model


@pytest.mark.parametrize("n_photons", [1, 2, 3, 4, 5])
def test_unbunched_embedding_equals_original(n_photons):
    reference, merlin_model = seeded_pair(n_photons, seed=n_photons)
    assert merlin_model.computation_space == ml.ComputationSpace.UNBUNCHED
    assert merlin_model.embedding_dimension == math.comb(6, n_photons)
    assert merlin_model.output_keys == list(reference.output_basis)
    x = torch.rand(9, 12, dtype=torch.float64)
    with torch.no_grad():
        assert torch.allclose(merlin_model(x), reference(x), atol=1e-12, rtol=0)


def test_same_initialization_and_global_rng_untouched():
    reference, merlin_model = seeded_pair(2, seed=0)
    torch.manual_seed(0)
    QuantumMetricModel("simulation", leading_ones(2), None, False)
    after_reference = torch.rand(3)
    torch.manual_seed(0)
    MerlinMetricModel(leading_ones(2))
    after_merlin = torch.rand(3)
    # The minibatch stream draws from the global RNG right after model creation.
    assert torch.equal(after_reference, after_merlin)
    assert torch.equal(merlin_model.input_k, reference.input_k)
    assert torch.equal(merlin_model.layer.mp, reference.params[0:15])
    assert torch.equal(merlin_model.layer.mt, reference.params[15:30])


def test_all_parameters_receive_gradients():
    _, merlin_model = seeded_pair(3, seed=1)
    merlin_model(torch.rand(5, 12, dtype=torch.float64)).sum().backward()
    parameters = [p for p in merlin_model.parameters() if p.requires_grad]
    assert sum(p.numel() for p in parameters) == 68
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in parameters)


def test_fock_space_with_perfect_indistinguishability_matches_unbunched():
    _, ideal = seeded_pair(3, seed=2)
    _, noisy = seeded_pair(3, seed=2, indistinguishability=1.0)
    assert noisy.computation_space == ml.ComputationSpace.FOCK
    assert noisy.embedding_dimension == 20
    x = torch.rand(6, 12, dtype=torch.float64)
    with torch.no_grad():
        assert torch.allclose(noisy(x), ideal(x), atol=1e-10, rtol=0)


def test_single_photon_is_invariant_to_indistinguishability():
    _, ideal = seeded_pair(1, seed=3)
    _, noisy = seeded_pair(1, seed=3, indistinguishability=0.8)
    x = torch.rand(6, 12, dtype=torch.float64)
    with torch.no_grad():
        assert torch.allclose(noisy(x), ideal(x), atol=1e-10, rtol=0)


def test_distinguishable_photons_follow_classical_statistics():
    """Indistinguishability 0: P(i, j) = |U_ia|^2 |U_jb|^2 + |U_ja|^2 |U_ib|^2."""
    reference, noisy = seeded_pair(2, seed=4, indistinguishability=0.0)
    x = torch.rand(4, 12, dtype=torch.float64)
    with torch.no_grad():
        intensities = reference.unitaries(x).abs() ** 2  # (B, out, in)
        expected = []
        for key in noisy.output_keys:
            i, j = [mode for mode, count in enumerate(key) if count]
            expected.append(
                intensities[:, i, 0] * intensities[:, j, 1]
                + intensities[:, j, 0] * intensities[:, i, 1]
            )
        expected = F.normalize(torch.stack(expected, dim=1).sqrt(), dim=1)
        assert torch.allclose(noisy(x), expected, atol=1e-10, rtol=0)


def test_uniform_loss_leaves_postselected_distribution_unchanged():
    """With n-photon post-selection, uniform transmittance only rescales the rate."""
    x = torch.rand(3, 12, dtype=torch.float64)
    embeddings = []
    for noise in (
        pcvl.NoiseModel(indistinguishability=0.9),
        pcvl.NoiseModel(indistinguishability=0.9, transmittance=0.6),
    ):
        torch.manual_seed(5)
        layer = ml.QuantumLayer(
            circuit=build_circuit(),
            trainable_parameters=["mt", "mp", "o", "tt", "tp"],
            input_parameters=["x"],
            input_state=list(leading_ones(2)),
            n_photons=2,
            measurement_strategy=ml.MeasurementStrategy.probs(
                computation_space=ml.ComputationSpace.FOCK
            ),
            noise=noise,
            dtype=torch.float64,
        )
        keys = [tuple(k) for k in layer.output_keys]
        kept = [
            keys.index(k)
            for k in itertools.product((0, 1), repeat=6)
            if sum(k) == 2 and k in keys
        ]
        with torch.no_grad():
            probabilities = layer(x)[:, kept]
        embeddings.append(F.normalize(probabilities.sqrt(), dim=1))
    assert torch.allclose(embeddings[0], embeddings[1], atol=1e-10, rtol=0)


def test_rejects_bunched_inputs():
    with pytest.raises(ValueError, match="collision-free"):
        MerlinMetricModel((2, 0, 0, 0, 0, 0))
