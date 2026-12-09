from __future__ import annotations

import math

import pytest
import torch
from common import PROJECT_DIR  # noqa: F401  (puts the repository root on sys.path)
from lib import circuit, gradients


def _random_case(n_qubits: int, n_layers: int, seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.rand(4, n_qubits, generator=generator, dtype=torch.float64) * 2 - 1
    angles = [
        (torch.rand(n_qubits // 2, generator=generator, dtype=torch.float64) * 2 - 1)
        * math.pi
        for _ in range(n_layers)
    ]
    return inputs, angles


def test_butterfly_layout_matches_paper_figure_1():
    assert circuit.butterfly_layers(8) == [
        [(0, 1), (2, 3), (4, 5), (6, 7)],
        [(0, 2), (1, 3), (4, 6), (5, 7)],
        [(0, 4), (1, 5), (2, 6), (3, 7)],
    ]
    assert [circuit.butterfly_param_count(n) for n in (8, 16, 32)] == [12, 32, 80]


def test_invalid_qubit_count_is_rejected():
    with pytest.raises(ValueError):
        circuit.butterfly_layers(12)


def test_rbs_matrix_matches_equation_4():
    theta = torch.tensor(0.3, dtype=torch.float64)
    expected = torch.tensor(
        [
            [1, 0, 0, 0],
            [0, math.cos(0.3), -math.sin(0.3), 0],
            [0, math.sin(0.3), math.cos(0.3), 0],
            [0, 0, 0, 1],
        ],
        dtype=torch.float64,
    )
    assert torch.allclose(circuit.rbs_matrices(theta), expected)


def test_initial_state_is_magic_state_without_encoding():
    inputs = torch.zeros(1, 8, dtype=torch.float64)
    state = circuit.statevector_final_state(inputs, []).reshape(-1)
    nonzero = {
        index: value for index, value in enumerate(state.tolist()) if abs(value) > 1e-12
    }
    blocks = (0b0011, 0b1100)
    assert set(nonzero) == {(a << 4) | b for a in blocks for b in blocks}
    assert all(abs(value - 0.5) < 1e-12 for value in nonzero.values())


@pytest.mark.parametrize("n_qubits", [4, 8, 16])
def test_local_simulator_matches_statevector(n_qubits):
    max_layers = int(math.log2(n_qubits))
    for n_layers in range(max_layers + 1):
        inputs, angles = _random_case(n_qubits, n_layers, seed=n_layers)
        reference = circuit.statevector_z_expectations(inputs, angles)
        fast = circuit.local_z_expectations(inputs, angles)
        assert torch.allclose(reference, fast, atol=1e-12)


def test_parity_does_not_depend_on_butterfly_angles():
    inputs, angles = _random_case(8, 3)
    _, other_angles = _random_case(8, 3, seed=7)
    first = circuit.parity_expectation_from_state(
        circuit.statevector_final_state(inputs, angles)
    )
    second = circuit.parity_expectation_from_state(
        circuit.statevector_final_state(inputs, other_angles)
    )
    assert torch.allclose(first, second, atol=1e-12)


def test_full_depolarizing_noise_gives_zero_expectations():
    inputs, angles = _random_case(8, 3)
    noisy = circuit.local_z_expectations(inputs, angles, depolarizing_probability=1.0)
    assert torch.allclose(noisy, torch.zeros_like(noisy), atol=1e-12)


def test_shot_estimates_converge_to_exact_values():
    inputs, angles = _random_case(8, 3)
    exact = circuit.local_z_expectations(inputs, angles)
    sampled = circuit.sample_z_expectations(
        exact, 200_000, torch.Generator().manual_seed(0)
    )
    assert (sampled - exact).abs().max() < 0.02


def _exact_jacobian(evaluate, angles, layer_index):
    """Autograd Jacobian of the outputs w.r.t. one layer's angles."""

    def of_layer(layer):
        return evaluate([*angles[:layer_index], layer, *angles[layer_index + 1 :]])

    return torch.autograd.functional.jacobian(of_layer, angles[layer_index])


def test_four_term_shift_rule_matches_autograd():
    inputs, angles = _random_case(8, 3)

    def evaluate(layer_angles):
        return circuit.local_z_expectations(inputs, layer_angles)

    for layer_index in range(3):
        exact = _exact_jacobian(evaluate, angles, layer_index)
        shifted = gradients.per_parameter_shift_jacobian(evaluate, angles, layer_index)
        assert torch.allclose(exact, shifted, atol=1e-10)


def test_parallel_shift_is_exact_for_the_last_layer_only():
    inputs, angles = _random_case(8, 3)

    def evaluate(layer_angles):
        return circuit.local_z_expectations(inputs, layer_angles)

    jacobian = _exact_jacobian(evaluate, angles, 2)
    parallel = gradients.parallel_shift_derivative(evaluate, angles, 2)
    assert torch.allclose(parallel, jacobian.sum(dim=-1), atol=1e-10)
    # Every output of the last layer depends on exactly one of its gates.
    assert int((jacobian.abs() > 1e-9).any(dim=0).sum(dim=-1).max()) == 1

    first_layer_sum = _exact_jacobian(evaluate, angles, 0).sum(dim=-1)
    first_layer_parallel = gradients.parallel_shift_derivative(evaluate, angles, 0)
    assert (first_layer_parallel - first_layer_sum).abs().max() > 1e-3


def test_circuit_counts_match_paper_table_1():
    paper = {8: (48, 12), 16: (128, 16), 32: (320, 20), 64: (768, 24), 128: (1792, 28)}
    for n_qubits, (per_parameter, parallel) in paper.items():
        counts = gradients.circuit_counts(n_qubits)
        assert counts["per_parameter_shift"] == per_parameter
        assert counts["parallel_shift_all_layers"] == parallel
