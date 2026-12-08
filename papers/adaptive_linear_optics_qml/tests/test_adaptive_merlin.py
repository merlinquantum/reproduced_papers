"""Tests of the Phase 04 MerLin adaptation (``lib/adaptive_merlin.py``)."""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest

merlin = pytest.importorskip("merlin")
pcvl = pytest.importorskip("perceval")
torch = pytest.importorskip("torch")

from adaptive_linear_optics_qml.lib import adaptive_merlin  # noqa: E402
from adaptive_linear_optics_qml.lib.adaptive import (  # noqa: E402
    AdaptiveInterferometer,
    make_device,
    simulate_branches,
)
from adaptive_linear_optics_qml.lib.fock import (  # noqa: E402
    fock_basis,
    inner_product,
    squared_norm,
)
from adaptive_linear_optics_qml.lib.formulas import inner_product_lemma1  # noqa: E402

TOLERANCE = 1e-10


def _oracle_joint(device):
    return {
        (*p, *s): abs(a) ** 2
        for p, state in simulate_branches(device).items()
        for s, a in state.items()
    }


def _max_diff(left, right):
    return max(
        abs(left.get(key, 0.0) - right.get(key, 0.0)) for key in set(left) | set(right)
    )


@pytest.mark.parametrize("m,n,k", [(4, 2, 1), (5, 3, 2), (6, 3, 3)])
def test_joint_probabilities_match_oracle(m, n, k):
    device = make_device(m, n, k, seed=11, family="last_outcome")
    merlin_joint = adaptive_merlin.merlin_joint_probabilities(device)
    assert abs(sum(merlin_joint.values()) - 1.0) < TOLERANCE
    assert _max_diff(merlin_joint, _oracle_joint(device)) < TOLERANCE


def test_branch_states_match_oracle_elementwise():
    device = make_device(6, 3, 2, seed=4, family="last_outcome")
    merlin_states = adaptive_merlin.merlin_branch_states(device)
    oracle_states = simulate_branches(device)
    assert set(merlin_states) == set(oracle_states)
    for outcome, state in oracle_states.items():
        assert (
            abs(squared_norm(merlin_states[outcome]) - squared_norm(state)) < TOLERANCE
        )
        for occupation, amplitude in state.items():
            assert abs(merlin_states[outcome][occupation] - amplitude) < TOLERANCE


def test_merlin_inner_products_match_lemma1():
    device_u = make_device(6, 3, 2, seed=1, family="last_outcome")
    device_v = make_device(6, 3, 2, seed=2, family="last_outcome")
    states_u = adaptive_merlin.merlin_branch_states(device_u)
    states_v = adaptive_merlin.merlin_branch_states(device_v)
    for p, q in adaptive_merlin.all_adaptive_outcome_pairs(3, 2):
        value = inner_product(states_u.get(p, {}), states_v.get(q, {}))
        assert (
            abs(value - inner_product_lemma1(device_u, device_v, p, q)[0]) < TOLERANCE
        )


def test_last_outcome_family_depends_on_latest_outcome_only():
    device = make_device(6, 3, 3, seed=5, family="last_outcome")
    assert np.allclose(
        device.stage_unitary(3, (1, 0, 2)), device.stage_unitary(3, (0, 1, 2))
    )
    full = make_device(6, 3, 3, seed=5, family="full_prefix")
    assert not np.allclose(
        full.stage_unitary(3, (1, 0, 2)), full.stage_unitary(3, (0, 1, 2))
    )


def test_unsupported_devices_are_rejected_clearly():
    with pytest.raises(ValueError, match="last_outcome"):
        adaptive_merlin.build_experiment(
            make_device(5, 3, 2, seed=1, family="full_prefix")
        )
    with pytest.raises(ValueError, match="n > m - k"):
        adaptive_merlin.build_experiment(
            make_device(6, 4, 3, seed=1, family="last_outcome")
        )
    with pytest.raises(ValueError, match="k >= 1"):
        adaptive_merlin.build_experiment(
            make_device(4, 2, 0, seed=1, family="last_outcome")
        )


def test_block_uses_fock_space_and_pnr_detectors():
    device = make_device(5, 2, 2, seed=3, family="last_outcome")
    experiment = adaptive_merlin.build_experiment(device)
    detectors = [c for _, c in experiment.flatten() if isinstance(c, pcvl.Detector)]
    assert len(detectors) == device.num_adaptive
    assert adaptive_merlin.COMPUTATION_SPACE == merlin.ComputationSpace.FOCK
    assert adaptive_merlin.describe(device)["computation_space"] == "FOCK"


def _full_prefix_experiment(device):
    m, n, k = device.num_modes, device.num_photons, device.num_adaptive
    experiment = pcvl.Experiment(m)
    experiment.add(0, pcvl.Unitary(pcvl.Matrix(device.stage_unitary(0, ()))))
    for stage in range(1, k + 1):
        experiment.add(stage - 1, pcvl.Detector.pnr())
        provider = pcvl.FFCircuitProvider(
            stage, 0, pcvl.Unitary(pcvl.Matrix(np.eye(m - stage)))
        )
        for prefix in (p for r in range(n + 1) for p in fock_basis(stage, r)):
            provider.add_configuration(
                list(prefix),
                pcvl.Unitary(pcvl.Matrix(device.stage_unitary(stage, prefix))),
            )
        experiment.add(0, provider)
    return experiment


def test_pin_merlin_bug_full_prefix_provider_falls_back_to_default():
    """MerLin 0.4.1 bug 1, pinned for the MerLin team report.

    For a provider keyed on the full outcome prefix, Perceval's own
    feed-forward simulator matches the oracle, but MerLin applies the all-zero
    default configuration. If this test fails, MerLin's behaviour changed:
    re-check the supported family in ``lib/adaptive_merlin.py``.
    """
    device = AdaptiveInterferometer(5, 3, 2, seed=11)
    experiment = _full_prefix_experiment(device)
    oracle = _oracle_joint(device)

    processor = pcvl.Processor("SLOS", experiment)
    processor.with_input(pcvl.BasicState(list(device.input_state)))
    processor.min_detected_photons_filter(0)
    perceval_probs = {
        tuple(s): float(v) for s, v in processor.probs()["results"].items()
    }
    assert _max_diff(perceval_probs, oracle) < TOLERANCE

    block = merlin.FeedForwardBlock(
        _full_prefix_experiment(device),
        input_state=list(device.input_state),
        dtype=torch.float64,
    )
    values = block()[0].detach().numpy()
    merlin_probs = {
        tuple(key): float(v) for key, v in zip(block.output_keys, values, strict=True)
    }
    assert _max_diff(merlin_probs, oracle) > 1e-3

    def default_stage_two(stage, prefix, dimension):
        return device.stage_unitary(stage, (0, 0) if stage == 2 else prefix)

    fallback = AdaptiveInterferometer(5, 3, 2, seed=11, stage_factory=default_stage_two)
    assert _max_diff(merlin_probs, _oracle_joint(fallback)) < TOLERANCE


def test_pin_merlin_bug_more_photons_than_remaining_modes():
    """MerLin 0.4.1 bug 2, pinned: n > m - k fails although it is a valid Fock situation."""
    device = make_device(6, 4, 3, seed=7, family="last_outcome")
    m, n, k = 6, 4, 3
    experiment = pcvl.Experiment(m)
    experiment.add(0, pcvl.Unitary(pcvl.Matrix(device.stage_unitary(0, ()))))
    for stage in range(1, k + 1):
        experiment.add(stage - 1, pcvl.Detector.pnr())
        provider = pcvl.FFCircuitProvider(
            1, 0, pcvl.Unitary(pcvl.Matrix(np.eye(m - stage)))
        )
        for count in range(n + 1):
            prefix = (0,) * (stage - 1) + (count,)
            provider.add_configuration(
                [count], pcvl.Unitary(pcvl.Matrix(device.stage_unitary(stage, prefix)))
            )
        experiment.add(stage - 1, provider)
    with pytest.raises(ValueError, match="Cannot place"):
        block = merlin.FeedForwardBlock(
            experiment, input_state=list(device.input_state), dtype=torch.float64
        )
        block()


def test_supported_grid_points_are_all_valid():
    for m, n, k in product(range(4, 9), range(2, 5), range(1, 4)):
        if n <= m - k:
            adaptive_merlin.check_supported(
                make_device(m, n, k, seed=0, family="last_outcome")
            )
