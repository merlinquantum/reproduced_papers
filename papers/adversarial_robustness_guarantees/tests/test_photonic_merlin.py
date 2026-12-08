"""Phase 04 MerLin adaptation: conventions, exactness and runner integration."""

from __future__ import annotations

import json
import math
from copy import deepcopy

import common  # noqa: F401  (puts the repository root on sys.path)
import numpy as np
import pytest
import torch
from adversarial_robustness_guarantees.lib import adversary as adv
from adversarial_robustness_guarantees.lib import photonic_merlin as pm
from adversarial_robustness_guarantees.lib.statevector import (
    haar_states,
    product_state,
    z0_expectation,
)
from common import PROJECT_DIR, REPO_ROOT, load_runtime_ready_config, requires_mnist

from runtime_lib.config import deep_update, load_config
from runtime_lib.dtypes import resolve_config_dtypes


@pytest.fixture
def generator():
    return torch.Generator().manual_seed(7)


def _ry(angle: float) -> np.ndarray:
    return pm.u2_block(0.0, 0.0, angle, 0.0)


def _full_single_photon_unitary(theta, phi, adversary, mesh, n_photons, depth):
    """Independent numpy build of preparation, adversary and mesh."""
    n_modes = 2 * n_photons
    front = np.eye(n_modes, dtype=complex)
    for pair in range(n_photons):
        prepare = np.diag([1.0, np.exp(1j * phi[pair])]) @ _ry(theta[pair])
        a, b, c = adversary[3 * pair : 3 * pair + 3]
        attack = (
            np.diag([np.exp(1j * c), 1.0]) @ _ry(b) @ np.diag([np.exp(1j * a), 1.0])
        )
        front[2 * pair : 2 * pair + 2, 2 * pair : 2 * pair + 2] = attack @ prepare
    return pm.mesh_unitary(mesh, n_modes, depth) @ front


@pytest.mark.parametrize("n_photons, depth", [(2, 3), (3, 4)])
def test_merlin_probabilities_match_exact_permanents(n_photons, depth, generator):
    circuit = pm.DualRailPhotonicCircuit(n_photons, depth)
    theta = math.pi * torch.rand(n_photons, generator=generator, dtype=torch.float64)
    phi = 2 * math.pi * torch.rand(n_photons, generator=generator, dtype=torch.float64)
    adversary = pm.haar_adversary_params(1, n_photons, generator)[0]
    mesh = pm.haar_block_params(1, circuit.n_blocks, generator)[0]
    probabilities = circuit.layer(theta[None], phi[None], adversary[None], mesh[None])[
        0
    ]

    basis = pm.fock_basis(2 * n_photons, n_photons)
    unitary = _full_single_photon_unitary(
        theta.numpy(), phi.numpy(), adversary.numpy(), mesh.numpy(), n_photons, depth
    )
    amplitudes = pm.fock_unitary(unitary, basis)[
        :, basis.index(tuple([1, 0] * n_photons))
    ]
    exact = {state: abs(value) ** 2 for state, value in zip(basis, amplitudes)}
    merlin = dict(zip(map(tuple, circuit.layer.output_keys), probabilities.tolist()))
    assert set(merlin) == set(exact)
    for state, value in exact.items():
        assert merlin[state] == pytest.approx(value, abs=1e-10)


def test_identity_mesh_reproduces_qubit_z0(generator):
    n_photons = 3
    states = haar_states((16, n_photons), 2, generator)
    theta, phi = pm.dual_rail_angles(states)
    circuit = pm.DualRailPhotonicCircuit(n_photons, depth=1)
    identity_mesh = torch.zeros(circuit.mesh_size, dtype=torch.float64)
    no_attack = torch.zeros(3 * n_photons, dtype=torch.float64)
    photonic = circuit(theta, phi, no_attack, identity_mesh)
    qubit = z0_expectation(product_state(states), n_photons)
    assert torch.allclose(photonic, qubit, atol=1e-10)


def test_pair0_swap_adversary_flips_every_prediction(generator):
    n_photons = 2
    states = haar_states((32, n_photons), 2, generator)
    theta, phi = pm.dual_rail_angles(states)
    circuit = pm.DualRailPhotonicCircuit(n_photons, depth=1)
    identity_mesh = torch.zeros(circuit.mesh_size, dtype=torch.float64)
    clean = circuit(theta, phi, torch.zeros(6, dtype=torch.float64), identity_mesh)
    swap_pair0 = torch.tensor([0.0, math.pi, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    attacked = circuit(theta, phi, swap_pair0, identity_mesh)
    assert torch.allclose(attacked, -clean, atol=1e-10)


def test_haar_blocks_have_haar_u2_moments(generator):
    angles = pm.haar_block_params(40000, 1, generator)[:, :4].numpy()
    overlaps = np.array([abs(pm.u2_block(*row)[0, 0]) ** 2 for row in angles[:20000]])
    # Haar U(2): |U_00|^2 uniform, so mean 1/2 and second moment 1/3.
    assert overlaps.mean() == pytest.approx(0.5, abs=0.01)
    assert (overlaps**2).mean() == pytest.approx(1 / 3, abs=0.01)


def test_fock_unitary_is_unitary_and_swap_anticommutes_with_label(generator):
    n_photons, depth = 3, 4
    basis = pm.fock_basis(2 * n_photons, n_photons)
    mesh = pm.haar_block_params(1, len(pm.mesh_block_modes(6, depth)), generator)[0]
    fock = pm.fock_unitary(pm.mesh_unitary(mesh.numpy(), 6, depth), basis)
    assert np.allclose(fock.conj().T @ fock, np.eye(len(basis)), atol=1e-10)
    label = np.diag(pm.click_difference_weights(basis).numpy())
    swap = pm.swap01_operator(basis)
    assert np.allclose(swap @ label @ swap, -label)


def test_local_swap_sits_at_the_sector_baseline_and_scrambling_adds_loe(generator):
    n_photons = 2
    basis = pm.fock_basis(4, n_photons)
    swap = pm.swap01_operator(basis)
    # On a fixed photon-number sector even a local operator carries the
    # entanglement of the sector projector sum_k P_k^A (x) P_{n-k}^B.
    baseline = pm.sector_operator_entropies(np.eye(len(basis)), basis, cut_modes=2)
    local = pm.sector_operator_entropies(swap, basis, cut_modes=2)
    assert local["S2"] == pytest.approx(baseline["S2"], abs=1e-9)
    assert baseline["S2"] > 0.0
    mesh = pm.haar_block_params(1, len(pm.mesh_block_modes(4, 4)), generator)[0]
    fock = pm.fock_unitary(pm.mesh_unitary(mesh.numpy(), 4, 4), basis)
    scrambled = pm.sector_operator_entropies(fock.conj().T @ swap @ fock, basis, 2)
    assert scrambled["S2"] > baseline["S2"] + 0.1


def test_adversary_training_breaks_a_local_mesh(generator):
    n_photons = 2
    states = haar_states((256, n_photons), 2, generator)
    theta, phi = pm.dual_rail_angles(states)
    circuit = pm.DualRailPhotonicCircuit(n_photons, depth=1)
    mesh = pm.haar_block_params(2, circuit.n_blocks, generator)
    settings = adv.AdversaryTrainingConfig(
        0.1, 16, 3, "identity", 1000, 64, "u3", None, "per_adversary"
    )
    params, history = pm.train_photonic_adversary(
        circuit, mesh, theta, phi, settings, generator, "test"
    )
    assert params.shape == (2, 6) and history[-1] < history[0] or len(history) == 1
    readings = pm.photonic_attack_metrics(circuit, mesh, theta, phi, None, [params], 64)
    # A depth-1 mesh acts inside the pairs, so a product adversary can undo it.
    assert float(readings["sign_flip"][0].min()) > 0.9


def test_attack_metrics_match_a_direct_computation(generator):
    n_photons = 2
    states = haar_states((40, n_photons), 2, generator)
    theta, phi = pm.dual_rail_angles(states)
    labels = torch.where(torch.rand(40, generator=generator) > 0.5, 1.0, -1.0).double()
    circuit = pm.DualRailPhotonicCircuit(n_photons, depth=3)
    mesh = pm.haar_block_params(2, circuit.n_blocks, generator)
    attack = pm.haar_adversary_params(2, n_photons, generator)
    readings = pm.photonic_attack_metrics(
        circuit, mesh, theta, phi, labels, [attack], 16
    )
    clean = circuit(
        theta[None], phi[None], torch.zeros(2, 1, 6, dtype=torch.float64), mesh[:, None]
    )
    attacked = circuit(theta[None], phi[None], attack[:, None], mesh[:, None])
    flips = torch.sign(attacked) != torch.sign(clean)
    correct = torch.sign(clean) == labels
    assert torch.allclose(readings["sign_flip"][0], flips.double().mean(-1))
    assert torch.allclose(
        readings["flip_probability"][0],
        ((1 - torch.sign(clean) * attacked) / 2).mean(-1),
    )
    assert torch.allclose(
        readings["correct_to_wrong"][0],
        (flips & correct).double().sum(-1) / correct.double().sum(-1),
    )


def test_unsupported_adversary_settings_are_rejected():
    settings = adv.AdversaryTrainingConfig(
        0.1, 16, 1, "identity", 10, 64, "rotation_vector", None, "shared"
    )
    with pytest.raises(ValueError, match="u3"):
        pm.validate_adversary_settings(settings)


def _overlay(name: str) -> dict:
    cfg = deep_update(
        deepcopy(load_runtime_ready_config()),
        load_config(PROJECT_DIR / "configs" / name),
    )
    cfg["data_root"] = str(REPO_ROOT / "data")
    return resolve_config_dtypes(cfg)


@pytest.mark.parametrize(
    "config_name, expected_files",
    [
        (
            "e11_photonic_random_mesh_reduced_merlin.json",
            ["photonic_product_adversary.npz"],
        ),
        pytest.param(
            "e12_photonic_mnist_reduced_merlin.json", [], marks=requires_mnist
        ),
        ("e13_photonic_loe_reduced_merlin.json", ["photonic_loe.npz"]),
    ],
)
def test_photonic_runs_write_contract_artifacts(tmp_path, config_name, expected_files):
    from adversarial_robustness_guarantees.lib import runner as paper_runner

    cfg = _overlay(config_name)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    paper_runner.train_and_evaluate(cfg, run_dir)
    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["status"] == "COMPLETED"
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["artifacts"] == expected_files
    if "hardware" in metrics:
        assert metrics["hardware"]["n_modes"] == 2 * cfg["n_qubits"]
        assert metrics["hardware"]["postselection"] == "none"
    log = (run_dir / "run.log").read_text()
    assert log.count("RUN_COMPLETED") == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_photonic_forward_and_gradient_match_on_cuda(generator):
    n_photons = 3
    circuit = pm.DualRailPhotonicCircuit(n_photons, depth=4)
    states = haar_states((8, n_photons), 2, generator)
    theta, phi = pm.dual_rail_angles(states)
    mesh = pm.haar_block_params(2, circuit.n_blocks, generator)
    attack = pm.haar_adversary_params(2, n_photons, generator)
    results = {}
    for device in ("cpu", "cuda"):
        moved = circuit.to(device)
        params = attack.to(device).clone().requires_grad_(True)
        y = moved(
            theta.to(device)[None],
            phi.to(device)[None],
            params[:, None],
            mesh.to(device)[:, None],
        )
        y.sum().backward()
        results[device] = (y.detach().cpu(), params.grad.cpu())
    assert torch.allclose(results["cpu"][0], results["cuda"][0], atol=1e-9)
    assert torch.allclose(results["cpu"][1], results["cuda"][1], atol=1e-9)
