from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch
from common import load_runtime_ready_config
from lib.photonic_merlin import (
    KIND_BEAM_SPLITTER,
    build_layer,
    build_mesh_circuit,
    expectation_and_gradient,
    forward_cell_modes,
    pair_correlation_weights,
    sample_phases,
)
from lib.runner import train_and_evaluate

DTYPE = torch.float64
DEVICE = torch.device("cpu")
PREPARATION_THETA = math.pi / 4


def _layer(num_modes=6, block_depth=4, structure="mirrored", space="unbunched"):
    return build_layer(
        num_modes, block_depth, 1, structure, PREPARATION_THETA, space, DTYPE, DEVICE
    )


def test_layout_counts_and_reported_parameter():
    cells = forward_cell_modes(6, 4)
    assert len(cells) == 3 + 2 + 3 + 2
    _, layout = build_mesh_circuit(6, 4, 1, "mirrored", PREPARATION_THETA)
    assert layout.num_parameters == 4 * len(cells)
    # Mirrored: the last cell is the inverse of the first one; its last phase is the
    # internal one on modes (0, 1).
    assert layout.last_beam_splitter_on_first_pair() == layout.num_parameters - 1
    _, plain_layout = build_mesh_circuit(6, 4, 1, "plain", PREPARATION_THETA)
    # Plain: the last cell is a forward MZI on modes (0, 1): internal, then external phase.
    assert (
        plain_layout.last_beam_splitter_on_first_pair()
        == plain_layout.num_parameters - 2
    )
    assert plain_layout.kinds[-2] == KIND_BEAM_SPLITTER
    assert layout.columns.max() == 2 * 4 - 1


@pytest.mark.parametrize("space", ["unbunched", "fock"])
def test_identity_block_phases_return_the_prepared_state(space):
    """With identity-block phases the trainable part is the identity, so the
    output distribution is that of the fixed preparation column alone,
    whatever the random forward phases are."""
    layer, layout, _ = _layer(space=space)
    generator = torch.Generator().manual_seed(0)
    phases = sample_phases("identity_block", "mirrored", layout, 5, generator, DTYPE)
    zeros = sample_phases("zeros", "mirrored", layout, 1, generator, DTYPE)
    assert not torch.allclose(
        phases[:, : layout.num_parameters // 2], torch.zeros(()).to(DTYPE)
    )
    assert torch.allclose(layer(phases), layer(zeros).expand(5, -1), atol=1e-10)


def test_computation_space_and_detector_model_are_the_configured_ones():
    num_modes = 6
    unbunched_layer, _, input_occupation = _layer(num_modes, space="unbunched")
    fock_layer, _, _ = _layer(num_modes, space="fock")
    assert input_occupation == [1, 0, 1, 0, 1, 0]
    unbunched_keys = [tuple(key) for key in unbunched_layer.output_keys]
    fock_keys = [tuple(key) for key in fock_layer.output_keys]
    # Threshold detection: collision-free patterns only, C(6, 3) of them.
    assert len(unbunched_keys) == math.comb(6, 3)
    assert max(max(key) for key in unbunched_keys) == 1
    # Photon-number resolution: all C(6 + 3 - 1, 3) patterns, with bunching.
    assert len(fock_keys) == math.comb(8, 3)
    assert max(max(key) for key in fock_keys) == 3
    assert all(sum(key) == 3 for key in fock_keys)


def test_observable_weights_follow_the_occupations():
    keys = [(1, 0, 1, 0), (0, 1, 1, 0), (1, 0, 0, 1), (2, 0, 0, 0), (0, 0, 1, 1)]
    weights = pair_correlation_weights(keys, DTYPE, DEVICE)
    assert weights.tolist() == [1.0, -1.0, -1.0, 0.0, 0.0]


@pytest.mark.parametrize("space", ["unbunched", "fock"])
def test_boundary_gradient_at_identity_is_analytic_and_size_independent(space):
    """The last internal phase of the mirrored block acts as exp(i d G) with
    G = C^dagger n_0 C = (1 - sigma_y) / 2 on the dual-rail qubit of modes (0, 1).
    The preparation MZI (internal phase a = pi/4) leaves that qubit with
    <X> = sin(a), <Z> = -cos(a), <Y> = 0, so <Z0 Z1> = cos^2(a) = 1/2 and
    |dE/dd| = |<X0><Z1>| = sin(2a) / 2 = 1/2 in every trial and for every
    number of modes."""
    for num_modes in (4, 8):
        layer, layout, _ = _layer(num_modes, block_depth=4, space=space)
        weights = pair_correlation_weights(layer.output_keys, DTYPE, DEVICE)
        phases = sample_phases(
            "identity_block",
            "mirrored",
            layout,
            6,
            torch.Generator().manual_seed(1),
            DTYPE,
        )
        expectation, gradient = expectation_and_gradient(
            layer, weights, phases, trial_chunk=4
        )
        assert torch.allclose(
            expectation, torch.full((6,), 0.5, dtype=DTYPE), atol=1e-9
        )
        reported = gradient[:, layout.last_beam_splitter_on_first_pair()]
        assert torch.allclose(
            reported.abs(), torch.full((6,), 0.5, dtype=DTYPE), atol=1e-9
        )
        assert torch.allclose(reported, reported[0].expand(6), atol=1e-9)
        # The first internal phase is the mirror image of the last one.
        assert torch.allclose(gradient[:, 0].abs(), reported.abs(), atol=1e-9)
        # The external phase of the last cell has a real generator at the identity,
        # and the prepared state is real up to a global phase: no first-order effect.
        assert torch.allclose(gradient[:, -2], torch.zeros(6, dtype=DTYPE), atol=1e-9)


def test_gradient_matches_finite_differences_and_is_seed_deterministic():
    layer, layout, _ = _layer(4, block_depth=2, structure="plain")
    weights = pair_correlation_weights(layer.output_keys, DTYPE, DEVICE)
    phases = sample_phases(
        "random", "plain", layout, 2, torch.Generator().manual_seed(3), DTYPE
    )
    again = sample_phases(
        "random", "plain", layout, 2, torch.Generator().manual_seed(3), DTYPE
    )
    assert torch.equal(phases, again)
    _, gradient = expectation_and_gradient(layer, weights, phases, trial_chunk=2)
    step = 1e-6
    for index in (0, 3, layout.num_parameters - 2):
        shifted_up, shifted_down = phases.clone(), phases.clone()
        shifted_up[:, index] += step
        shifted_down[:, index] -= step
        with torch.no_grad():
            difference = (
                layer(shifted_up).to(DTYPE) @ weights
                - layer(shifted_down).to(DTYPE) @ weights
            ) / (2 * step)
        assert torch.allclose(gradient[:, index], difference, atol=1e-6)


def test_identity_block_needs_the_mirrored_structure():
    _, layout = build_mesh_circuit(4, 2, 1, "plain", PREPARATION_THETA)
    with pytest.raises(ValueError, match="mirrored"):
        sample_phases("identity_block", "plain", layout, 1, torch.Generator(), DTYPE)


def test_reduced_merlin_run_writes_evidence_and_hardware_fields(tmp_path):
    cfg = load_runtime_ready_config("fig1a_merlin_reduced")
    run_dir = tmp_path / "run"
    train_and_evaluate(cfg, run_dir)
    status = json.loads((run_dir / "run_status.json").read_text())
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert status["status"] == "COMPLETED"
    assert metrics["computation_space"] == "unbunched"
    hardware = metrics["hardware"]["6"]
    for field in (
        "computation_space",
        "detector_model",
        "photon_number",
        "number_of_modes",
        "input_state",
        "encoding",
        "measurement_strategy",
        "postselection",
        "simulator_or_qpu",
        "shot_count",
        "wall_clock_seconds",
        "seeds",
    ):
        assert field in hardware, field
    assert hardware["photon_number"] == 3 and hardware["number_of_modes"] == 6
    identity = metrics["arms"]["identity_block"]["reported_by_mode_count"]
    assert identity["4"]["mean_square"] == pytest.approx(0.25, abs=1e-9)
    assert identity["6"]["mean_square"] == pytest.approx(0.25, abs=1e-9)
    assert identity["6"]["variance"] == pytest.approx(0.0, abs=1e-12)
    maps = np.load(run_dir / "merlin_gradient_maps.npz")
    assert (
        maps["random/m6/rep0/mean_square"].shape == maps["layout/plain/m6/kinds"].shape
    )


# --- Amplitude-input model (Fig. 1(b) and Fig. 2 adaptations) ---

from common import mnist_is_available  # noqa: E402
from lib.photonic_merlin import (  # noqa: E402
    AmplitudeInputModel,
    collision_free_occupations,
    embed_in_collision_free_space,
    image_qubits_for_modes,
)

requires_mnist = pytest.mark.skipif(
    not mnist_is_available(),
    reason="MNIST is not under <data_root>/BP_identity_init/mnist (see README, Data).",
)


def _amplitude_model(
    num_modes=6, block_depth=3, num_blocks=2, structure="mirrored", space="unbunched"
):
    return AmplitudeInputModel(
        num_modes, block_depth, num_blocks, structure, space, DTYPE, DEVICE
    )


def test_collision_free_space_and_image_size():
    occupations = collision_free_occupations(6, 3)
    assert len(occupations) == math.comb(6, 3)
    assert occupations[0] == (1, 1, 1, 0, 0, 0)
    assert all(
        sum(occupation) == 3 and max(occupation) == 1 for occupation in occupations
    )
    assert [image_qubits_for_modes(modes) for modes in (4, 6, 8, 10)] == [2, 4, 6, 7]
    padded = embed_in_collision_free_space(torch.eye(4, dtype=DTYPE), 6)
    assert padded.shape == (4, 6)
    assert torch.equal(padded[:, 4:], torch.zeros((4, 2), dtype=DTYPE))
    with pytest.raises(ValueError, match="do not fit"):
        embed_in_collision_free_space(torch.eye(8, dtype=DTYPE), 6)


def test_isometry_is_an_isometry_and_identity_blocks_give_the_identity():
    model = _amplitude_model(space="fock")
    generator = torch.Generator().manual_seed(0)
    random_phases = sample_phases(
        "random", "mirrored", model.layout, 3, generator, DTYPE
    )
    isometry = model.isometry(random_phases)
    assert isometry.shape == (3, math.comb(8, 3), math.comb(6, 3))
    gram = isometry.conj().transpose(1, 2) @ isometry
    assert torch.allclose(
        gram, torch.eye(20, dtype=gram.dtype).expand(3, -1, -1), atol=1e-10
    )

    identity_phases = sample_phases(
        "identity_block", "mirrored", model.layout, 3, generator, DTYPE
    )
    identity_isometry = model.isometry(identity_phases)
    for column, occupation in enumerate(model.input_occupations):
        row = model.output_keys.index(occupation)
        assert torch.allclose(
            identity_isometry[:, row, column].abs(),
            torch.ones(3, dtype=DTYPE),
            atol=1e-9,
        )


@pytest.mark.parametrize("space", ["unbunched", "fock"])
def test_amplitude_model_matches_the_layer_for_a_basis_input(space):
    """A basis-state input through the isometry must give the same detection
    probabilities as MerLin's QuantumLayer run on that Fock input."""
    num_modes, block_depth, num_blocks = 6, 3, 2
    model = AmplitudeInputModel(
        num_modes, block_depth, num_blocks, "plain", space, DTYPE, DEVICE
    )
    layer, layout, input_occupation = build_layer(
        num_modes, block_depth, num_blocks, "plain", None, space, DTYPE, DEVICE
    )
    phases = sample_phases(
        "random", "plain", layout, 4, torch.Generator().manual_seed(5), DTYPE
    )
    reference = layer(phases).to(DTYPE)
    reference_keys = [tuple(key) for key in layer.output_keys]

    basis_state = torch.zeros(
        (4, len(model.input_occupations), 1), dtype=torch.complex128
    )
    basis_state[:, model.input_occupations.index(tuple(input_occupation)), 0] = 1
    probabilities = model.probabilities(model.isometry(phases) @ basis_state)[:, :, 0]
    for index, key in enumerate(reference_keys):
        assert torch.allclose(
            probabilities[:, model.output_keys.index(key)],
            reference[:, index],
            atol=1e-10,
        )


def test_amplitude_gradient_matches_finite_differences():
    model = _amplitude_model(
        num_modes=4, block_depth=2, num_blocks=1, structure="plain"
    )
    generator = torch.Generator().manual_seed(8)
    phases = sample_phases("random", "plain", model.layout, 2, generator, DTYPE)
    states = torch.nn.functional.normalize(
        torch.rand((2, 6), generator=generator, dtype=DTYPE), dim=1
    ).to(torch.complex128)
    _, gradient = model.expectation_and_gradient(phases, states, trial_chunk=1)
    step = 1e-6
    for index in (0, 5, model.layout.num_parameters - 2):
        shifted_up, shifted_down = phases.clone(), phases.clone()
        shifted_up[:, index] += step
        shifted_down[:, index] -= step
        with torch.no_grad():
            up = model.expectation(model.isometry(shifted_up), states[:, :, None])[:, 0]
            down = model.expectation(model.isometry(shifted_down), states[:, :, None])[
                :, 0
            ]
        assert torch.allclose(gradient[:, index], (up - down) / (2 * step), atol=1e-6)


@requires_mnist
def test_reduced_photonic_classifier_run(tmp_path):
    cfg = load_runtime_ready_config("fig2_merlin_reduced")
    run_dir = tmp_path / "run"
    train_and_evaluate(cfg, run_dir)
    status = json.loads((run_dir / "run_status.json").read_text())
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert status["status"] == "COMPLETED" and status["dataset"]["name"] == "mnist"
    assert metrics["hardware"]["photon_number"] == 3
    assert metrics["hardware"]["computation_space"] == "UNBUNCHED"
    start = {
        arm: values["repetitions"][0]["evaluations"][0]["accuracy"]["mean"]
        for arm, values in metrics["arms"].items()
    }
    # Identity-block and all-zero circuits are both the identity at the start.
    assert start["identity_block"] == pytest.approx(start["zeros"], abs=1e-12)
    curves = np.load(run_dir / "training_curves.npz")
    assert curves["identity_block/rep0/expectation_gradient_variance"].shape == (
        10,
        curves["layout/modes"].shape[0],
    )
    assert np.isfinite(curves["random/rep0/train_objective"]).all()


@requires_mnist
def test_photonic_classifier_trial_chunk_does_not_change_the_training(tmp_path):
    """Splitting the trials of an update over several backward passes is a
    memory control only: the curves must agree to rounding error."""
    curves = {}
    for trial_chunk in (6, 2):
        cfg = load_runtime_ready_config("fig2_merlin_reduced")
        cfg["photonic"] = {**cfg["photonic"], "trial_chunk": trial_chunk}
        cfg["arms"] = [arm for arm in cfg["arms"] if arm["name"] == "random"]
        run_dir = tmp_path / f"chunk{trial_chunk}"
        train_and_evaluate(cfg, run_dir)
        curves[trial_chunk] = np.load(run_dir / "training_curves.npz")
    for key in ("train_objective", "gradient_variance", "eval_accuracy"):
        assert np.allclose(
            curves[6][f"random/rep0/{key}"],
            curves[2][f"random/rep0/{key}"],
            rtol=1e-6,
            atol=1e-9,
        )


@requires_mnist
def test_reduced_photonic_image_gradient_run(tmp_path):
    cfg = load_runtime_ready_config("fig1b_merlin_reduced")
    run_dir = tmp_path / "run"
    train_and_evaluate(cfg, run_dir)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["input"] == "mnist_amplitude"
    assert set(metrics["arms"]) == {"identity_block", "random"}
    assert "amplitude encoding" in metrics["hardware"]["6"]["encoding"]


def test_photonic_classifier_rejects_the_fock_space(tmp_path):
    cfg = load_runtime_ready_config("fig2_merlin_reduced")
    cfg["photonic"] = {**cfg["photonic"], "computation_space": "fock"}
    with pytest.raises(ValueError, match="unbunched"):
        train_and_evaluate(cfg, tmp_path / "run")
