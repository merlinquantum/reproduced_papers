from __future__ import annotations

import json
import math

import merlin as ml
import numpy as np
import perceval as pcvl
import pytest
import torch
from common import load_runtime_ready_config
from quantum_kernel_alignment_sgd.lib import runner as qka_runner
from quantum_kernel_alignment_sgd.lib.kernels import ry_angles
from quantum_kernel_alignment_sgd.lib.photonic_kernel_merlin import (
    PAIR_INPUT_STATE,
    PAIR_PARAMETER_NAMES,
    PhotonicCovariantFeatureMap,
    PhotonicFidelityKernel,
    pair_circuit_inputs,
)

NUM_PAIRS = 3
HALF_PI = math.pi / 2
PHOTONIC_FEATURE_MAP = {
    "kind": "covariant_photonic_merlin",
    "entangler_gate": None,
    "entangler_map": [],
}


def _kernel(shots=None, seed=0):
    feature_map = PhotonicCovariantFeatureMap(NUM_PAIRS, "cpu", torch.float64)
    shot_rng = None if shots is None else np.random.default_rng(seed)
    return PhotonicFidelityKernel(feature_map, shots, 1.0, shot_rng)


def _pair_unitary(x_angle, z_angle, beam_splitter_angle):
    """``Rx(-2x) Rz(-2z) Ry(a)`` as in ``lib/feature_map.py``."""
    cos_a, sin_a = math.cos(beam_splitter_angle / 2), math.sin(beam_splitter_angle / 2)
    reference = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    rz = np.diag([np.exp(1j * z_angle), np.exp(-1j * z_angle)])
    rx = np.array(
        [
            [math.cos(x_angle), 1j * math.sin(x_angle)],
            [1j * math.sin(x_angle), math.cos(x_angle)],
        ]
    )
    return rx @ rz @ reference


def _reference_kernel(left, left_angles, right, right_angles):
    """Product over pairs of ``|perm(U_k(y)^dag U_k(x))|^2`` (input ``|1,1>``)."""
    kernel = np.ones((len(left), len(right)))
    for row, (x_features, x_angle) in enumerate(zip(left, left_angles, strict=True)):
        for column, (y_features, y_angle) in enumerate(
            zip(right, right_angles, strict=True)
        ):
            for pair in range(NUM_PAIRS):
                u_x = _pair_unitary(
                    x_features[2 * pair], x_features[2 * pair + 1], x_angle
                )
                u_y = _pair_unitary(
                    y_features[2 * pair], y_features[2 * pair + 1], y_angle
                )
                transfer = u_y.conj().T @ u_x
                permanent = (
                    transfer[0, 0] * transfer[1, 1] + transfer[0, 1] * transfer[1, 0]
                )
                kernel[row, column] *= abs(permanent) ** 2
    return kernel


def _random_samples(count, seed):
    rng = np.random.default_rng(seed)
    features = rng.uniform(-math.pi, math.pi, size=(count, 2 * NUM_PAIRS))
    angles = rng.uniform(0.0, math.pi, size=count)
    return features, angles


def test_kernel_matches_two_photon_permanent_reference():
    left, left_angles = _random_samples(4, seed=0)
    right, right_angles = _random_samples(5, seed=1)
    kernel = _kernel()
    values = kernel.evaluate(left, left_angles, right, right_angles, "training")
    reference = _reference_kernel(
        left, (left_angles - HALF_PI) / 2, right, (right_angles - HALF_PI) / 2
    )
    assert values.shape == (4, 5)
    np.testing.assert_allclose(values, reference, atol=1e-12)
    assert kernel.evaluations == {"training": 20, "evaluation": 0}


def test_pair_kernel_matches_merlin_fidelity_kernel_on_the_inverse_circuit():
    # merlin.FidelityKernel returns |<s| U(x1) U^dag(x2) |s>|^2 (0.4.1), so the
    # overlap of U(x)|s> states is obtained from the inverse circuit.
    features, angles = _random_samples(4, seed=2)
    inputs = pair_circuit_inputs(torch.as_tensor(features), torch.as_tensor(angles))
    # U^dag = Ry(-a) PS(-z), PS(z) Rx(-2x): the same gates in reverse order.
    inverse_circuit = pcvl.Circuit(2)
    inverse_circuit.add(0, pcvl.BS.Rx(theta=pcvl.P("in_1")))
    inverse_circuit.add(0, pcvl.PS(pcvl.P("in_2")))
    inverse_circuit.add(1, pcvl.PS(pcvl.P("in_3")))
    inverse_circuit.add(0, pcvl.BS.Ry(theta=pcvl.P("in_4")))
    inverse_inputs = -inputs[:, [3, 1, 2, 0]]
    merlin_kernel = ml.FidelityKernel(
        ml.FeatureMap(
            circuit=inverse_circuit,
            input_size=len(PAIR_PARAMETER_NAMES),
            input_parameters=["in"],
            dtype=torch.float64,
        ),
        input_state=list(PAIR_INPUT_STATE),
        force_psd=False,
        dtype=torch.float64,
    )
    with torch.no_grad():
        inversion_test = merlin_kernel(inverse_inputs, inverse_inputs).numpy()

    states = _kernel().feature_map.pair_states(
        torch.as_tensor(features), torch.as_tensor(angles)
    )
    flat_states = states.reshape(-1, states.shape[-1])
    overlaps = (flat_states.conj() @ flat_states.T).abs().numpy() ** 2
    np.testing.assert_allclose(inversion_test, overlaps, atol=1e-10)


def test_layer_uses_fock_space_two_photons_and_no_trainable_parameter():
    feature_map = _kernel().feature_map
    layer = feature_map.layer
    assert feature_map.computation_space is ml.ComputationSpace.FOCK
    assert layer.output_keys == [(2, 0), (1, 1), (0, 2)]
    assert sum(parameter.numel() for parameter in layer.parameters()) == 0
    assert feature_map.num_photons == 2 * NUM_PAIRS
    assert feature_map.num_modes == 2 * NUM_PAIRS
    features, angles = _random_samples(6, seed=3)
    states = feature_map.pair_states(torch.as_tensor(features), torch.as_tensor(angles))
    assert states.shape == (6, NUM_PAIRS, 3)
    assert states.dtype == torch.complex128
    np.testing.assert_allclose(states.abs().pow(2).sum(-1).numpy(), 1.0, atol=1e-12)
    # Away from the symmetric angles the bunched outcomes are populated.
    assert states[:, :, [0, 2]].abs().max() > 0.1


def test_aligned_reference_state_is_invariant_under_pauli_rotations():
    features, _ = _random_samples(1, seed=4)
    shifted = features.copy()
    # Right-multiplying pair 0 by Pauli X maps (x, z) to (x - pi/2, -z); by
    # Pauli Z on pair 1, (x, z) to (x, z - pi/2).
    shifted[0, 0] -= HALF_PI
    shifted[0, 1] *= -1
    shifted[0, 3] -= HALF_PI
    kernel = _kernel()
    aligned = ry_angles(HALF_PI, np.array([HALF_PI]))
    misaligned = ry_angles(0.0, np.array([HALF_PI]))
    aligned_value = kernel.evaluate(features, aligned, shifted, aligned, "training")
    misaligned_value = kernel.evaluate(
        features, misaligned, shifted, misaligned, "training"
    )
    np.testing.assert_allclose(aligned_value, 1.0, atol=1e-12)
    assert misaligned_value[0, 0] < 0.9


def test_aligned_points_repeat_every_pi_and_the_kernel_every_two_pi():
    features, _ = _random_samples(3, seed=5)
    structures = np.full(3, HALF_PI)
    kernel = _kernel()
    first = kernel.gram(features, ry_angles(0.3, structures), "training")
    full_turn = kernel.gram(
        features, ry_angles(0.3 + 2 * math.pi, structures), "training"
    )
    half_turn = kernel.gram(features, ry_angles(0.3 + math.pi, structures), "training")
    np.testing.assert_allclose(first, full_turn, atol=1e-12)
    # theta + pi gives another kernel (reference state |1,1> rotated by a
    # balanced beam splitter), which is Pauli-invariant too when aligned.
    assert np.abs(first - half_turn).max() > 1e-3
    shifted = features.copy()
    shifted[:, 0] -= HALF_PI
    shifted[:, 1] *= -1
    for aligned_theta in (HALF_PI, HALF_PI + math.pi):
        angles = ry_angles(aligned_theta, structures)
        values = kernel.evaluate(features, angles, shifted, angles, "training")
        np.testing.assert_allclose(np.diag(values), 1.0, atol=1e-12)


def test_shots_are_seeded_and_decay_is_rejected():
    features, angles = _random_samples(5, seed=6)
    first = _kernel(shots=64, seed=1).gram(features, angles, "training")
    second = _kernel(shots=64, seed=1).gram(features, angles, "training")
    exact = _kernel().gram(features, angles, "training")
    np.testing.assert_array_equal(first, second)
    np.testing.assert_allclose(first * 64, np.round(first * 64))
    assert np.abs(first - exact).max() > 0
    feature_map = PhotonicCovariantFeatureMap(NUM_PAIRS, "cpu", torch.float64)
    with pytest.raises(ValueError, match="fidelity_decay"):
        PhotonicFidelityKernel(feature_map, None, 0.7, None)


def _photonic_config():
    cfg = load_runtime_ready_config()
    cfg["feature_map"] = dict(PHOTONIC_FEATURE_MAP)
    cfg["pegasos"].update({"num_steps": 12, "evaluate_every": 4})
    return cfg


def test_runner_builds_the_photonic_kernel_from_the_config(tmp_path):
    cfg = _photonic_config()
    cfg["kernel"]["shots"] = 256
    run_dir = tmp_path / "photonic"
    run_dir.mkdir()
    qka_runner.train_and_evaluate(cfg, run_dir)
    status = json.loads((run_dir / "run_status.json").read_text())
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert status["status"] == "COMPLETED"
    setup = metrics["photonic_setup"]
    assert setup["computation_space"] == "FOCK"
    assert setup["photon_number"] == 20
    assert setup["number_of_modes"] == 20
    assert setup["input_state"] == [1] * 20
    assert setup["shot_count"] == 256
    per_seed = metrics["variants"]["reported"]["per_seed"][0]
    assert per_seed["training_kernel_evaluations"] > 0

    qubit_dir = tmp_path / "qubit"
    qubit_dir.mkdir()
    qubit_cfg = load_runtime_ready_config()
    qubit_cfg["pegasos"].update({"num_steps": 12, "evaluate_every": 4})
    qubit_cfg["kernel"]["shots"] = 256
    qka_runner.train_and_evaluate(qubit_cfg, qubit_dir)
    qubit_metrics = json.loads((qubit_dir / "metrics.json").read_text())
    assert "photonic_setup" not in qubit_metrics
    with np.load(run_dir / "trajectories.npz") as photonic:
        with np.load(qubit_dir / "trajectories.npz") as qubit:
            key = "reported/seed_42/theta"
            assert not np.array_equal(photonic[key], qubit[key])


def test_runner_rejects_qubit_entangler_settings_for_the_photonic_kernel(tmp_path):
    cfg = _photonic_config()
    cfg["feature_map"]["entangler_map"] = [[0, 1]]
    with pytest.raises(ValueError, match="no entangler"):
        qka_runner.train_and_evaluate(cfg, tmp_path)
    cfg = _photonic_config()
    cfg["feature_map"]["kind"] = "unknown"
    with pytest.raises(ValueError, match=r"feature_map\.kind"):
        qka_runner.train_and_evaluate(cfg, tmp_path)
