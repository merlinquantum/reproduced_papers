"""Checks of the entangled (authors' ``ent_gates`` / ``ent_prep``) QSP sensor path."""

from __future__ import annotations

import numpy as np
import torch
from lib.qubit_sensors import QSPSensor, build_sensor
from scipy.linalg import expm

SZ = np.diag([1.0, -1.0]).astype(complex)
SX = np.array([[0, 1], [1, 0]], dtype=complex)
EYE = np.eye(2, dtype=complex)
HADAMARD = expm(-1j * (np.pi / 2) * (SZ + SX) / np.sqrt(2))


def _on_qubit(gate, qubit, num_qubits):
    full = np.ones((1, 1), dtype=complex)
    for other in range(num_qubits):
        full = np.kron(full, gate if other == qubit else EYE)
    return full


def _general(coefficients):
    return expm(-1j * (coefficients + coefficients.conj().T) / 2)


def _dense_entangled(model, u):
    """Dense-matrix version of the authors' full-register NQS_MQ_QSP_Model forward."""
    num_qubits = model.num_qubits
    theta = model.theta.detach().numpy()
    zeta = model.zeta.detach().numpy()
    hadamard_all = np.eye(1, dtype=complex)
    for _ in range(num_qubits):
        hadamard_all = np.kron(hadamard_all, HADAMARD)
    psi = np.zeros(2**num_qubits, dtype=complex)
    psi[0] = 1
    psi = hadamard_all @ psi
    psi = _general(model.preparation_coefficients[0].numpy()) @ psi
    for layer in range(model.num_layers):
        for qubit in range(num_qubits):
            psi = (
                _on_qubit(expm(-0.5j * theta[layer, qubit] * SZ), qubit, num_qubits)
                @ psi
            )
            angle = u[qubit % len(u)] + zeta[layer, qubit]
            sensing = np.cos(angle) * EYE + 1j * np.sin(angle) * SX
            psi = _on_qubit(sensing, qubit, num_qubits) @ psi
        psi = _general(model.entangler_coefficients[layer].numpy()) @ psi
    for qubit in range(num_qubits):
        psi = _on_qubit(expm(-0.5j * theta[-1, qubit] * SZ), qubit, num_qubits) @ psi
    psi = _general(model.entangler_coefficients[-1].numpy()) @ psi
    return np.abs(hadamard_all @ psi) ** 2


def _model(**kwargs):
    return QSPSensor(
        num_qubits=2,
        num_layers=3,
        num_shots=1,
        input_dim=2,
        num_classes=2,
        generator=np.random.default_rng(7),
        **kwargs,
    )


def test_entangled_path_matches_dense_circuit():
    model = _model(entangling_gates=True, entangling_preparation=True)
    u = np.array([[0.3, -1.1], [2.0, 0.4]])
    probs = model.joint_probabilities(torch.tensor(u)).detach().numpy()
    for row, point in zip(probs, u):
        np.testing.assert_allclose(row, _dense_entangled(model, point), atol=1e-12)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)


def test_identity_entanglers_reduce_to_product_sensor():
    entangled = _model(entangling_gates=True, entangling_preparation=True)
    product = _model()
    product.load_state_dict(
        {k: v for k, v in entangled.state_dict().items() if "coefficients" not in k}
    )
    entangled.entangler_coefficients.zero_()
    entangled.preparation_coefficients.zero_()
    u = torch.tensor([[0.2, 0.9], [-0.5, 1.7], [3.0, 0.1]], dtype=torch.float64)
    torch.testing.assert_close(
        entangled.joint_probabilities(u), product.joint_probabilities(u)
    )


def test_angle_initialization_does_not_depend_on_entanglers():
    entangled = _model(entangling_gates=True, entangling_preparation=True)
    product = _model()
    torch.testing.assert_close(entangled.theta, product.theta)
    torch.testing.assert_close(entangled.zeta, product.zeta)


def test_entangler_trainability_flag():
    fixed = _model(entangling_gates=True, entangling_preparation=True)
    trained = _model(
        entangling_gates=True, entangling_preparation=True, entangler_trainable=True
    )
    fixed_names = {name for name, _ in fixed.named_parameters()}
    trained_names = {name for name, _ in trained.named_parameters()}
    assert "entangler_coefficients" not in fixed_names
    assert {"entangler_coefficients", "preparation_coefficients"} <= trained_names
    u = torch.tensor([[0.2, 0.9], [-0.5, 1.7]], dtype=torch.float64)
    trained.joint_probabilities(u)[:, 0].sum().backward()
    assert trained.entangler_coefficients.grad.abs().sum() > 0


def test_build_sensor_requires_entangler_keys():
    model_cfg = {
        "sensor": "qcs",
        "num_qubits": 2,
        "num_layers": 2,
        "num_shots": 1,
        "entangling_gates": True,
        "entangling_preparation": True,
        "entangler_trainable": False,
    }
    model = build_sensor(model_cfg, 2, 2, np.random.default_rng(0))
    assert model.entangling_gates and model.entangling_preparation
    del model_cfg["entangler_trainable"]
    try:
        build_sensor(model_cfg, 2, 2, np.random.default_rng(0))
    except KeyError:
        return
    raise AssertionError("missing entangler_trainable must fail")
