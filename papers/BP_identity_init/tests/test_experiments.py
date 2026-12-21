from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from common import load_runtime_ready_config, mnist_is_available
from lib.haar import haar_gradient_variance_formula, sample_haar_columns
from lib.runner import train_and_evaluate

requires_mnist = pytest.mark.skipif(
    not mnist_is_available(),
    reason="MNIST is not under <data_root>/BP_identity_init/mnist (see README, Data).",
)


def _run(config_name, tmp_path, **overrides):
    cfg = load_runtime_ready_config(config_name)
    cfg.update(overrides)
    run_dir = tmp_path / "run"
    train_and_evaluate(cfg, run_dir)
    status = json.loads((run_dir / "run_status.json").read_text())
    metrics = json.loads((run_dir / "metrics.json").read_text())
    return run_dir, status, metrics


def test_default_run_writes_the_evidence_files(tmp_path):
    run_dir, status, metrics = _run(None, tmp_path)
    for filename in (
        "run.log",
        "run_status.json",
        "config_snapshot.json",
        "metrics.json",
        "training_curves.npz",
    ):
        assert (run_dir / filename).is_file(), filename
    assert status["status"] == "COMPLETED"
    assert status["metrics_path"] == "metrics.json"
    assert status["error"] is None
    log_text = (run_dir / "run.log").read_text(encoding="utf-8")
    assert log_text.count("RUN_STARTED") == 1
    assert log_text.count("RUN_COMPLETED") == 1
    assert log_text.count("TRAIN_ITERATION_COMPLETED") == 2 * 5
    assert metrics["experiment"] == "training"


def test_unknown_experiment_is_recorded_as_failed(tmp_path):
    cfg = load_runtime_ready_config()
    cfg["experiment"] = {"name": "does_not_exist"}
    run_dir = tmp_path / "run"
    with pytest.raises(ValueError, match="Unknown experiment"):
        train_and_evaluate(cfg, run_dir)
    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["status"] == "FAILED"
    assert status["error"]["type"] == "ValueError"
    assert "RUN_FAILED" in (run_dir / "run.log").read_text(encoding="utf-8")


def test_vqe_training_lowers_the_energy_of_identity_blocks(tmp_path):
    _, _, metrics = _run("fig4_reduced", tmp_path)
    evaluations = metrics["arms"]["identity_block"]["repetitions"][0]["evaluations"]
    assert [point["iteration"] for point in evaluations] == [0, 10, 20]
    assert evaluations[-1]["energy"]["mean"] < evaluations[0]["energy"]["mean"]
    assert metrics["exact_ground_energy"] <= evaluations[-1]["energy"]["mean"]
    # Both the identity-block and the all-zero circuit start as the identity, so
    # every arm starts from the energy of the fixed input state B|0>.
    zero_start = metrics["arms"]["zeros"]["repetitions"][0]["evaluations"][0]["energy"][
        "mean"
    ]
    assert evaluations[0]["energy"]["mean"] == pytest.approx(zero_start, abs=1e-9)


def test_gradient_variance_of_first_gate_does_not_depend_on_qubit_count(tmp_path):
    run_dir, _, metrics = _run("fig1a_reduced", tmp_path)
    first_layer = metrics["arms"]["identity_block"]["reported_parameters"][
        "first_layer"
    ]
    by_qubit_count = first_layer["variance_by_qubit_count"]
    # The rest of the circuit is the identity, so the gradient only depends on
    # the gate axis: -1/(2 sqrt(2)) for X, -1/4 for Y and 0 for Z with the
    # sqrt(H) input and half-angle rotations. Its variance over the three axes
    # is 0.0220 for every qubit count.
    for entry in by_qubit_count.values():
        assert 0.012 < entry["mean"] < 0.032
    random_slope = metrics["arms"]["random"]["reported_parameters"]["first_layer"][
        "log_linear_slope_per_qubit"
    ]
    assert random_slope < 0
    maps = np.load(run_dir / "gradient_variance_maps.npz")
    assert maps["identity_block/n4/rep0"].shape == (20, 4)
    assert len(maps.files) == 2 * 3 * 2


def test_gradient_variance_map_for_vqe_circuit(tmp_path):
    run_dir, _, metrics = _run("fig3_reduced", tmp_path)
    maps = np.load(run_dir / "gradient_variance_maps.npz")
    assert maps["identity_block/n4/rep0"].shape == (16, 4)
    assert metrics["arms"]["random"]["map_summary"]["4"]["max"] > 0


@requires_mnist
def test_qnn_training_and_mnist_gradient_variance_run(tmp_path):
    run_dir, status, metrics = _run("fig2_reduced", tmp_path / "qnn")
    assert status["dataset"]["name"] == "mnist"
    evaluations = metrics["arms"]["identity_block"]["repetitions"][0]["evaluations"]
    assert all(0.0 <= point["accuracy"]["mean"] <= 1.0 for point in evaluations)
    curves = np.load(run_dir / "training_curves.npz")
    assert curves["identity_block/rep0/gradient_variance"].shape == (20, 12, 6)
    assert curves["identity_block/rep0/expectation_gradient_variance"].shape == (
        20,
        12,
        6,
    )
    assert curves["zeros/rep0/eval_accuracy"].shape == (3, 8)

    _, _, variance_metrics = _run("fig1b_reduced", tmp_path / "variance")
    assert set(variance_metrics["arms"]) == {"identity_block", "random"}


@requires_mnist
def test_classical_baseline_runs_and_fits_the_training_subset(tmp_path):
    _, _, metrics = _run("fig2_classical_reduced", tmp_path)
    assert metrics["num_features"] == 64
    assert 0.5 <= metrics["converged"]["train_accuracy"] <= 1.0
    assert len(metrics["matched_protocol"]["repetitions"][0]["accuracy_mean"]) == 3


def test_haar_formula_matches_monte_carlo_for_two_qubits():
    dimension, num_samples = 4, 200_000
    columns = sample_haar_columns(
        num_samples, dimension, 2, torch.Generator().manual_seed(0), torch.complex128
    )
    # Columns of a unitary are orthonormal.
    overlaps = (columns[:, :, 0].conj() * columns[:, :, 1]).sum(dim=1)
    assert overlaps.abs().max() < 1e-10
    observable = torch.tensor([1.0, -1.0, -1.0, 1.0], dtype=torch.float64)
    gradients = (
        -2 * (columns[:, :, 0].conj() * observable * columns[:, :, 1]).sum(dim=1).imag
    )
    pauli_x = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128)
    generator_matrix = torch.kron(pauli_x, torch.eye(2, dtype=torch.complex128))
    predicted = haar_gradient_variance_formula(generator_matrix, observable)
    assert predicted == pytest.approx(2 * 4 / 15)
    assert float(gradients.mean()) == pytest.approx(0.0, abs=0.01)
    assert float(gradients.var()) == pytest.approx(predicted, rel=0.03)


def test_haar_check_experiment_runs(tmp_path):
    _, _, metrics = _run("haar_check_reduced", tmp_path)
    for entry in metrics["qubit_counts"].values():
        assert entry["ratio_sample_to_formula"] == pytest.approx(1.0, rel=0.15)


def test_arm_filter_runs_a_subset_with_identical_numbers(tmp_path):
    _, _, all_arms = _run("fig4_reduced", tmp_path / "all")
    _, _, one_arm = _run("fig4_reduced", tmp_path / "one", arm_filter="zeros")
    assert list(one_arm["arms"]) == ["zeros"]
    assert (
        one_arm["arms"]["zeros"]["repetitions"][0]["evaluations"]
        == all_arms["arms"]["zeros"]["repetitions"][0]["evaluations"]
    )


def test_seed_offset_reproduces_a_later_repetition(tmp_path):
    """Repetition r of seed s equals repetition 0 of seed s + 1000 r, which is
    how repetitions are spread over parallel jobs."""
    _, _, two_repetitions = _run(
        "fig4_reduced", tmp_path / "two", repetitions=2, arm_filter="identity_block"
    )
    base_seed = load_runtime_ready_config("fig4_reduced")["seed"]
    _, _, shifted = _run(
        "fig4_reduced",
        tmp_path / "shifted",
        seed=base_seed + 1000,
        arm_filter="identity_block",
    )
    assert (
        shifted["arms"]["identity_block"]["repetitions"][0]["evaluations"]
        == two_repetitions["arms"]["identity_block"]["repetitions"][1]["evaluations"]
    )


def test_unknown_arm_in_filter_fails(tmp_path):
    cfg = load_runtime_ready_config()
    cfg["arm_filter"] = "identity_block,nope"
    with pytest.raises(ValueError, match="Unknown arm"):
        train_and_evaluate(cfg, tmp_path / "run")
