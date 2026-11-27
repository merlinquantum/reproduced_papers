"""Adversary options added for the Fig. 2d budget test (Phase 03, LOG.md)."""

from __future__ import annotations

import common  # noqa: F401  (puts the repository root on sys.path)
import pytest
import torch
from adversarial_robustness_guarantees.lib import adversary as adv
from adversarial_robustness_guarantees.lib.circuits import (
    build_circuit,
    fixed_circuit_z0,
)
from adversarial_robustness_guarantees.lib.statevector import (
    PAULI_X,
    PAULI_Y,
    PAULI_Z,
    haar_states,
)

N_QUBITS = 4
ENSEMBLE = 3


def _settings(**overrides) -> adv.AdversaryTrainingConfig:
    values = {
        "learning_rate": 0.05,
        "batch_size": 16,
        "epochs": 1,
        "init": "identity",
        "log_every": 100,
        "eval_chunk": 64,
        "parametrisation": "u3",
        "max_rotation": None,
        "batch_order": "shared",
    }
    values.update(overrides)
    return adv.AdversaryTrainingConfig(**values)


@pytest.fixture
def setup():
    generator = torch.Generator().manual_seed(4)
    circuit = build_circuit("haar_brickwork", N_QUBITS, 3, ENSEMBLE, generator)
    states = haar_states((128, N_QUBITS), 2, generator)
    return circuit, states


def test_rotation_vector_matrix_is_the_matrix_exponential():
    vectors = torch.tensor(
        [[0.0, 0.0, 0.0], [0.3, -1.2, 0.7], [3.0, 0.0, 0.0]], dtype=torch.float64
    )
    paulis = torch.stack([PAULI_X, PAULI_Y, PAULI_Z])
    expected = torch.linalg.matrix_exp(
        -0.5j * torch.einsum("bk,kij->bij", vectors.to(torch.complex128), paulis)
    )
    assert torch.allclose(adv.rotation_vector_matrix(vectors), expected, atol=1e-12)
    start = torch.zeros(1, 3, dtype=torch.float64, requires_grad=True)
    adv.rotation_vector_matrix(start).real.sum().backward()
    assert torch.isfinite(start.grad).all()


def test_budget_holds_after_training(setup):
    circuit, states = setup
    budget = 0.2
    params, _ = adv.train_product_adversary(
        circuit,
        N_QUBITS,
        ENSEMBLE,
        states,
        _settings(
            learning_rate=0.3, parametrisation="rotation_vector", max_rotation=budget
        ),
        torch.Generator().manual_seed(1),
        "budget",
    )
    lengths = params.norm(dim=-1)
    assert float(lengths.max()) <= budget + 1e-12
    # The large learning rate pushes at least one gate onto the budget sphere.
    assert float(lengths.max()) > 0.99 * budget


def test_per_adversary_batch_order_breaks_identical_adversaries(setup):
    circuit, states = setup
    # One shared classifier for every member, as in E10.
    shared_circuit = [
        [type(op)(op.qubits, op.matrix[:1].expand(ENSEMBLE, 4, 4)) for op in layer]
        for layer in circuit
    ]
    trained = {}
    for order in ("shared", "per_adversary"):
        trained[order], _ = adv.train_product_adversary(
            shared_circuit,
            N_QUBITS,
            ENSEMBLE,
            states,
            _settings(batch_order=order),
            torch.Generator().manual_seed(2),
            order,
        )
    assert torch.allclose(trained["shared"][0], trained["shared"][1])
    assert not torch.allclose(trained["per_adversary"][0], trained["per_adversary"][1])


def test_attack_metrics_sign_flip_matches_success_fraction(setup):
    circuit, states = setup
    params = torch.rand(
        ENSEMBLE,
        N_QUBITS,
        3,
        generator=torch.Generator().manual_seed(3),
        dtype=torch.float64,
    )
    labels = torch.sign(adv.clean_predictions(states, circuit, N_QUBITS, ENSEMBLE))[0]
    readings = adv.attack_metrics(states, labels, circuit, N_QUBITS, params, 50, "u3")
    expected = adv.success_fraction(states, circuit, N_QUBITS, params, 50)
    assert torch.allclose(readings["sign_flip"], expected)
    # With labels equal to member 0's clean predictions, member 0 has every
    # input correct, so its correct-to-wrong fraction equals its flip fraction.
    assert torch.isclose(readings["correct_to_wrong"][0], expected[0])
    assert torch.all(
        (readings["flip_probability"] >= 0) & (readings["flip_probability"] <= 1)
    )


def test_attack_metrics_match_a_direct_computation(setup):
    circuit, states = setup
    params = torch.rand(
        ENSEMBLE,
        N_QUBITS,
        3,
        generator=torch.Generator().manual_seed(6),
        dtype=torch.float64,
    )
    labels = torch.where(torch.arange(states.shape[0]) % 3 == 0, -1.0, 1.0).double()
    readings = adv.attack_metrics(states, labels, circuit, N_QUBITS, params, 40, "u3")
    clean = adv.clean_predictions(states, circuit, N_QUBITS, ENSEMBLE)
    attacked = fixed_circuit_z0(
        adv.attacked_product_states(states, params), circuit, N_QUBITS
    ).detach()
    clean_sign = torch.sign(clean)
    expected_probability = ((1 - clean_sign * attacked) / 2).mean(-1)
    correct = clean_sign == labels
    expected_broken = ((torch.sign(attacked) != labels) & correct).double().sum(
        -1
    ) / correct.double().sum(-1)
    assert torch.allclose(
        readings["flip_probability"], expected_probability, atol=1e-12
    )
    assert torch.allclose(readings["correct_to_wrong"], expected_broken, atol=1e-12)


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"parametrisation": "euler"}, "parametrisation"),
        ({"batch_order": "random"}, "batch_order"),
        ({"max_rotation": 0.5}, "max_rotation"),
    ],
)
def test_invalid_adversary_settings_are_rejected(overrides, message):
    with pytest.raises(ValueError, match=message):
        _settings(**overrides)
