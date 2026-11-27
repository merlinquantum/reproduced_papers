"""Device handling: CPU/CUDA parity of the simulation kernels and runner device rules.

The parity tests need a CUDA GPU and are skipped elsewhere; they run on the
remote L4 machine before any GPU experiment (LOG.md, Phase 03).
"""

from __future__ import annotations

import common  # noqa: F401  (puts the repository root on sys.path)
import pytest
import torch
from adversarial_robustness_guarantees.lib import adversary as adv
from adversarial_robustness_guarantees.lib.circuits import (
    build_circuit,
    circuit_to,
    fixed_circuit_z0,
)
from adversarial_robustness_guarantees.lib.classifiers import (
    QuantumBrickworkClassifier,
)
from adversarial_robustness_guarantees.lib.operators import (
    heisenberg,
    local_operator_entanglement,
    single_site_operator,
)
from adversarial_robustness_guarantees.lib.runner import train_and_evaluate
from adversarial_robustness_guarantees.lib.statevector import PAULI_X, haar_states

N_QUBITS = 5
DIM = 2**N_QUBITS
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device not available"
)


@pytest.fixture
def generator():
    return torch.Generator().manual_seed(11)


@requires_cuda
@pytest.mark.parametrize("family", ["hea", "haar_brickwork", "clifford"])
def test_heisenberg_and_loe_match_on_cuda(family, generator):
    circuit = build_circuit(family, N_QUBITS, 4, 2, generator)
    operator = single_site_operator(PAULI_X, 0, N_QUBITS).expand(2, -1, -1).clone()
    on_cpu = heisenberg(operator, circuit, N_QUBITS)
    on_cuda = heisenberg(operator.cuda(), circuit_to(circuit, "cuda"), N_QUBITS)
    assert torch.allclose(on_cuda.cpu(), on_cpu, atol=1e-10)
    cuts = list(range(1, N_QUBITS))
    loe_cpu = local_operator_entanglement(on_cpu, N_QUBITS, cuts)
    loe_cuda = local_operator_entanglement(on_cuda, N_QUBITS, cuts)
    for key in loe_cpu:
        assert torch.allclose(loe_cuda[key].cpu(), loe_cpu[key], atol=1e-8)


@requires_cuda
def test_approximate_attack_predictions_match_on_cuda(generator):
    circuit = build_circuit("hea", N_QUBITS, 4, 2, generator)
    states = haar_states((2, 7), DIM, generator)
    pauli = torch.tensor([1, 0, 3, 2, 1])
    angles = torch.tensor([[0.2, 0.9], [1.1, 0.4]], dtype=torch.float64)
    on_cpu = adv.approximate_attack_predictions(
        states, circuit, N_QUBITS, pauli, angles
    )
    on_cuda = adv.approximate_attack_predictions(
        states.cuda(), circuit_to(circuit, "cuda"), N_QUBITS, pauli, angles.cuda()
    )
    assert torch.allclose(on_cuda.cpu(), on_cpu, atol=1e-10)


@requires_cuda
def test_adversary_gradient_and_training_match_on_cuda(generator):
    circuit = build_circuit("haar_brickwork", N_QUBITS, 4, 3, generator)
    single_qubit = haar_states((64, N_QUBITS), 2, generator)
    params = torch.rand(3, N_QUBITS, 3, generator=generator, dtype=torch.float64)

    def gradient(device):
        local = params.to(device).requires_grad_(True)
        attacked = adv.attacked_product_states(single_qubit.to(device), local)
        fixed_circuit_z0(
            attacked, circuit_to(circuit, device), N_QUBITS
        ).sum().backward()
        return local.grad.cpu()

    assert torch.allclose(gradient("cuda"), gradient("cpu"), atol=1e-10)
    settings = adv.AdversaryTrainingConfig(
        0.05, 16, 1, "identity", 2, 32, "u3", None, "shared"
    )
    trained = {
        device: adv.train_product_adversary(
            circuit_to(circuit, device),
            N_QUBITS,
            3,
            single_qubit.to(device),
            settings,
            torch.Generator().manual_seed(3),
            "parity",
        )[0].cpu()
        for device in ("cpu", "cuda")
    }
    assert torch.allclose(trained["cuda"], trained["cpu"], atol=1e-8)


@requires_cuda
def test_classifier_forward_and_backward_match_on_cuda(generator):
    angles = torch.rand(16, N_QUBITS, generator=generator, dtype=torch.float64)
    results = {}
    for device in ("cpu", "cuda"):
        model = QuantumBrickworkClassifier(
            N_QUBITS, 3, 0.1, torch.Generator().manual_seed(5)
        ).to(device)
        output = model(angles.to(device))
        output.sum().backward()
        results[device] = (output.detach().cpu(), model.generator_params.grad.cpu())
    assert torch.allclose(results["cuda"][0], results["cpu"][0], atol=1e-10)
    assert torch.allclose(results["cuda"][1], results["cpu"][1], atol=1e-10)


def _minimal_cfg(experiment_name: str, device: str) -> dict:
    return {
        "experiment": {"name": experiment_name},
        "device": device,
        "dtype": "float64",
        "logging": {"level": "info"},
        "seed": 0,
    }


@pytest.mark.parametrize("device", ["mps", "cuda:0"])
def test_runner_rejects_unsupported_devices(device, tmp_path):
    # E1 is CPU-only; MPS is rejected for every experiment.
    with pytest.raises(ValueError, match="device|CPU only"):
        train_and_evaluate(_minimal_cfg("E1_theorem1_check", device), tmp_path)
