"""Phase 05 fair comparison (E14): threat-model matching, baseline set-up, attacks and runs."""

from __future__ import annotations

import json
import math
from copy import deepcopy

import common  # noqa: F401  (puts the repository root on sys.path)
import pytest
import torch
from adversarial_robustness_guarantees.lib import fair_comparison as fc
from adversarial_robustness_guarantees.lib import photonic_merlin as pm
from adversarial_robustness_guarantees.lib.classifiers import (
    ClassicalClassifier,
    QuantumBrickworkClassifier,
)
from adversarial_robustness_guarantees.lib.encodings import angle_encoding
from common import PROJECT_DIR, REPO_ROOT, load_runtime_ready_config, requires_mnist

from runtime_lib.config import deep_update, load_config
from runtime_lib.dtypes import resolve_config_dtypes


@pytest.fixture
def generator():
    return torch.Generator().manual_seed(11)


def _ry(angle: torch.Tensor) -> torch.Tensor:
    cos, sin = torch.cos(angle), torch.sin(angle)
    return torch.stack([torch.stack([cos, -sin]), torch.stack([sin, cos])]).to(
        torch.complex128
    )


def test_feature_shift_is_the_encoded_y_rotation(generator):
    # Amendment A1: x -> x + w is exactly exp(-i w sigma_y) on each encoded qubit.
    features = math.pi * torch.rand(5, 3, generator=generator, dtype=torch.float64)
    shift = math.pi * (2 * torch.rand(3, generator=generator, dtype=torch.float64) - 1)
    rotated = torch.stack(
        [
            torch.stack([_ry(shift[j]) @ angle_encoding(row)[j] for j in range(3)])
            for row in features
        ]
    )
    assert torch.allclose(rotated, angle_encoding(features + shift), atol=1e-12)


def test_photonic_feature_shift_equals_the_pair_rotation_adversary(generator):
    # Dual rail: the shift w_j is the per-pair adversary (a, b, c) = (0, 2 w_j, 0).
    n_photons, depth = 3, 3
    model = pm.PhotonicMeshClassifier(n_photons, depth, generator)
    features = math.pi * torch.rand(
        4, n_photons, generator=generator, dtype=torch.float64
    )
    shift = 0.7 * torch.ones(n_photons, dtype=torch.float64)
    adversary = torch.zeros(3 * n_photons, dtype=torch.float64)
    adversary[1::3] = 2 * shift
    via_adversary = model.circuit(
        2 * features, torch.zeros_like(features), adversary, model.mesh.detach()
    )
    with torch.no_grad():
        via_shift = model(features + shift)
    assert torch.allclose(via_adversary, via_shift, atol=1e-10)


@pytest.mark.parametrize("match_to", ["quantum", "photonic"])
def test_classical_models_are_parameter_matched_and_seeded(match_to):
    n_features = 6
    for depth in (1, 4, 15, 50):
        factories = fc.model_factories("classical", n_features, depth, match_to)
        target = (
            fc.quantum_parameter_count(n_features, depth)
            if match_to == "quantum"
            else fc.photonic_parameter_count(n_features, depth)
        )
        mlp_name = next(name for name in factories if name.startswith("mlp"))
        mlp = factories[mlp_name](torch.Generator().manual_seed(0))
        assert abs(mlp.parameter_count() - target) / target <= 0.10
        assert factories["logistic"](torch.Generator()).parameter_count() == 7
    state_before = torch.random.get_rng_state()
    first = fc.seeded_classical_classifier(6, 10, torch.Generator().manual_seed(3))
    second = fc.seeded_classical_classifier(6, 10, torch.Generator().manual_seed(3))
    assert torch.equal(torch.random.get_rng_state(), state_before)
    for left, right in zip(first.parameters(), second.parameters()):
        assert torch.equal(left, right)


def test_quantum_parameter_count_matches_the_model(generator):
    for n_qubits, depth in ((6, 4), (8, 15)):
        model = QuantumBrickworkClassifier(n_qubits, depth, 0.0, generator, init="haar")
        assert model.parameter_count() == fc.quantum_parameter_count(n_qubits, depth)
    mesh = pm.PhotonicMeshClassifier(6, 8, generator)
    assert mesh.parameter_count() == fc.photonic_parameter_count(6, 8)


def _toy_splits(generator, n_samples=400):
    features = math.pi * torch.rand(
        n_samples, 2, generator=generator, dtype=torch.float64
    )
    labels = torch.where(features[:, 0] > math.pi / 2, 1.0, -1.0).double()
    half = n_samples // 2
    return {
        "train": (features[:half], labels[:half]),
        "validation": (features[half : half + 100], labels[half : half + 100]),
        "test": (features[half + 100 :], labels[half + 100 :]),
    }


class _ConstantModel(torch.nn.Module):
    """Cannot learn: its output never depends on a trainable parameter."""

    def __init__(self):
        super().__init__()
        self.unused = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))

    def forward(self, features):
        return -torch.ones(features.shape[0], dtype=features.dtype) + 0 * self.unused


def test_restart_rule_accepts_good_and_excludes_failing_models(generator):
    splits = _toy_splits(generator)
    training = {
        "epochs": 3,
        "learning_rate": 0.05,
        "batch_size": 32,
        "min_validation_accuracy": 0.9,
        "max_attempts": 3,
    }
    good, accuracy, attempts, accepted = fc.train_with_restarts(
        lambda g: fc.seeded_classical_classifier(2, 0, g),
        splits,
        training,
        generator,
        torch.device("cpu"),
        "toy logistic",
    )
    assert accepted and attempts >= 1 and accuracy["validation"] >= 0.9
    built = []

    def failing_factory(g):
        built.append(1)
        return _ConstantModel()

    _, accuracy, attempts, accepted = fc.train_with_restarts(
        failing_factory, splits, training, generator, torch.device("cpu"), "constant"
    )
    assert not accepted and attempts == 3 and len(built) == 3


def test_linear_model_universal_shift_cannot_exceed_one_class(generator):
    # A common shift moves every input by the same amount along the normal of
    # a linear rule, so it flips one side only: success <= larger class share.
    splits = _toy_splits(generator, 1200)
    model = ClassicalClassifier(2, 0)
    with torch.no_grad():
        model.network.weight.copy_(torch.tensor([[4.0, 0.0]], dtype=torch.float64))
        model.network.bias.copy_(torch.tensor([-2 * math.pi], dtype=torch.float64))
    attack = {
        "eval_rows": 4096,
        "budget": math.pi,
        "n_adversaries_per_objective": 2,
        "learning_rate": 0.05,
        "batch_size": 32,
        "epochs": 1,
        "log_every": 100,
        "grid_points": 33,
        "grid_validation_inputs": 100,
        "n_random_shifts": 4,
        "targeted_inputs": 100,
        "targeted_steps": 20,
        "targeted_epsilons": [0.05, 0.4],
        "subset_seed": 1234,
    }
    record = fc.attack_classifier(model, splits, attack, generator, "toy")
    test_labels = splits["test"][1]
    shares = [
        float((test_labels > 0).double().mean()),
        float((test_labels < 0).double().mean()),
    ]
    assert record["s_univ"] <= max(shares) + 0.02
    # The grid reaches the ceiling; the monotone objective flips one whole
    # class (which one depends on the training data), unlike a stalled attack.
    assert record["attacks"]["grid"]["test_success"] >= max(shares) - 0.05
    assert (
        max(
            record["attacks"][f"mean_flip_probability_{i}"]["test_success"]
            for i in range(2)
        )
        >= min(shares) - 0.05
    )
    # Targeted PGD flips exactly the inputs within eps of the threshold x0 = pi/2.
    index = torch.randperm(
        splits["test"][0].shape[0], generator=torch.Generator().manual_seed(1234)
    )[:100]
    distance = (splits["test"][0][index, 0] - math.pi / 2).abs()
    for epsilon in (0.05, 0.4):
        expected = float((distance < epsilon).double().mean())
        assert record["targeted_flip_fraction"][f"{epsilon:g}"] == pytest.approx(
            expected, abs=0.02
        )


@pytest.mark.parametrize("family", ["quantum", "photonic"])
def test_universal_shift_gradient_reaches_quantum_and_photonic_inputs(
    family, generator
):
    n_features, depth = 3, 2
    factory = next(iter(fc.model_factories(family, n_features, depth, None).values()))
    model = factory(generator)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    features = math.pi * torch.rand(
        64, n_features, generator=generator, dtype=torch.float64
    )
    with torch.no_grad():
        clean = torch.sign(model(features))
    attack = {
        "n_adversaries_per_objective": 2,
        "budget": math.pi,
        "batch_size": 16,
        "epochs": 1,
        "log_every": 100,
        "learning_rate": 0.05,
    }
    shifts = fc.train_universal_shifts(
        model, features, clean, "mean_flip_probability", attack, generator, family
    )
    assert shifts.shape == (2, n_features)
    assert float(shifts.abs().max()) > 0.0
    assert not torch.allclose(shifts[0], shifts[1])  # independent batch orders


def test_grid_candidates_cover_every_single_feature_shift():
    grid = fc.grid_shift_candidates(3, 5, math.pi, torch.zeros(1, dtype=torch.float64))
    assert grid.shape == (15, 3)
    assert torch.equal((grid != 0).sum(-1) <= 1, torch.ones(15, dtype=torch.bool))
    assert torch.allclose(
        grid[5:10, 1], torch.linspace(-math.pi, math.pi, 5, dtype=torch.float64)
    )


def _overlay(name: str, **experiment) -> dict:
    cfg = deep_update(
        deepcopy(load_runtime_ready_config()),
        load_config(PROJECT_DIR / "configs" / name),
    )
    cfg["experiment"].update(experiment)
    cfg["data_root"] = str(REPO_ROOT / "data")
    return resolve_config_dtypes(cfg)


@requires_mnist
@pytest.mark.parametrize(
    "family, match_to, expected_models",
    [
        ("quantum", None, {"quantum"}),
        ("classical", "quantum", {"logistic", "mlp_h"}),
        ("photonic", None, {"photonic"}),
    ],
)
def test_e14_reduced_runs_write_comparison_records(
    tmp_path, family, match_to, expected_models
):
    from adversarial_robustness_guarantees.lib import runner as paper_runner

    overrides = {"model_family": family}
    if match_to:
        overrides["match_to"] = match_to
    cfg = _overlay("e14_matched_attack_reduced.json", **overrides)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    paper_runner.train_and_evaluate(cfg, run_dir)
    assert (
        json.loads((run_dir / "run_status.json").read_text())["status"] == "COMPLETED"
    )
    metrics = json.loads((run_dir / "metrics.json").read_text())
    records = metrics["records"]
    assert {
        record["model"].rstrip("0123456789") for record in records
    } == expected_models
    for record in records:
        if not record["accepted"]:
            continue
        assert record["strongest_attack"] in record["attacks"]
        assert len(record["attacks"]) == 5  # 2 + 2 trained, 1 grid
        assert 0.0 <= record["s_univ"] <= 1.0
        assert set(record["targeted_flip_fraction"]) == {"0.1", "0.8"}
        assert record["seconds"]["attack"] > 0.0
    if family == "photonic":
        assert metrics["hardware"]["n_modes"] == 2 * cfg["n_qubits"]


# ------------------------------------------------- comparison table (Phase 05 rule)

from adversarial_robustness_guarantees.lib import comparison_table as ct  # noqa: E402


def _row(system, model, n_features, depth, s_mean, s_std=0.0):
    return {
        "system": system,
        "model": model,
        "n_features": n_features,
        "depth": depth,
        "s_univ_mean": s_mean,
        "s_univ_std": s_std,
    }


def _rows(quantum_value, logistic_value, mlp_value, std=0.0):
    rows = []
    for n_features in (6, 8):
        for depth in (2, 15, 30, 50):
            rows += [
                _row("Q", "quantum", n_features, depth, quantum_value, std),
                _row("C", "logistic", n_features, depth, logistic_value, std),
                _row("C", "mlp", n_features, depth, mlp_value, std),
            ]
    return rows


def test_tie_tolerance_has_a_floor_and_grows_with_seed_spread():
    assert ct.tie_tolerance(0.0, 0.0) == pytest.approx(0.05)
    assert ct.tie_tolerance(0.1, 0.1) == pytest.approx(0.2)


@pytest.mark.parametrize(
    "values, outcome",
    [
        ((0.2, 0.6, 0.6), "SUPPORTED"),
        ((0.95, 0.55, 0.5), "UNSUPPORTED"),
        ((0.4, 0.6, 0.38), "PARTIALLY_SUPPORTED"),
        ((0.55, 0.53, 0.57), "UNRESOLVED"),
    ],
)
def test_decision_rule_outcomes(values, outcome):
    decision = ct.decide(_rows(*values), "Q", "C", [6, 8])
    # Deep cells are depth >= 2n only: {15, 30, 50} for n = 6, {30, 50} for n = 8.
    assert [(c["n_features"], c["depth"]) for c in decision["deep_cells"]] == [
        (6, 15),
        (6, 30),
        (6, 50),
        (8, 30),
        (8, 50),
    ]
    assert decision["outcome"] == outcome


def test_decision_counts_differences_within_seed_spread_as_ties():
    # 0.10 apart but seed std 0.1 gives tolerance 0.2: every cell is a tie.
    decision = ct.decide(_rows(0.5, 0.6, 0.6, std=0.1), "Q", "C", [6, 8])
    assert decision["outcome"] == "UNRESOLVED"
    assert all(cell["logistic"] == "tie" for cell in decision["deep_cells"])


def test_missing_classical_cell_makes_the_decision_unresolved():
    rows = [
        r
        for r in _rows(0.2, 0.6, 0.6)
        if not (r["model"] == "mlp" and r["depth"] == 50)
    ]
    assert ct.decide(rows, "Q", "C", [6, 8])["outcome"] == "UNRESOLVED"
