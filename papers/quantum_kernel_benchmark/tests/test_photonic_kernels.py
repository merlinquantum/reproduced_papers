"""Photonic (MerLin) kernels of the adaptation."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
import torch
from common import PROJECT_DIR  # noqa: F401  (puts the repository root on sys.path)
from lib.kernels import KernelSpec, embed, gram_matrix
from lib.photonic_kernels import (
    PHOTONIC_ARCHITECTURES,
    build_photonic_encoding,
    photonic_circuit_builder,
    photonic_features,
    photonic_mode_count,
    photonic_states,
    spaced_input_state,
)


def _encoding(name, num_features, num_photons, num_layers, seed):
    return build_photonic_encoding(
        name,
        photonic_mode_count(num_features),
        num_photons,
        num_features,
        num_layers,
        seed,
    )


def _permanent(matrix: np.ndarray) -> complex:
    size = matrix.shape[0]
    return sum(
        np.prod([matrix[row, column] for row, column in enumerate(permutation)])
        for permutation in itertools.permutations(range(size))
    )


def _oracle_unitaries(name, num_features, num_layers, seed, features):
    """U(x) from Perceval's unitary of the same circuit, independent of MerLin's simulator."""
    circuit = photonic_circuit_builder(
        name, num_features, num_layers, seed
    ).to_pcvl_circuit()
    parameters = {p.name: p for p in circuit.get_parameters(all_params=True)}
    unitaries = []
    for row in features:
        # Perceval names the phases of layer l "px<l><global index>", the
        # global index running 1..L*d over all layers (d feature modes).
        for layer_index in range(num_layers):
            for feature in range(num_features):
                name_index = layer_index * num_features + feature + 1
                parameters[f"px{layer_index}{name_index}"].set_value(
                    float(row[feature])
                )
        unitaries.append(np.array(circuit.compute_unitary(), dtype=complex))
    return unitaries


def _oracle_amplitudes(unitary, input_state, output_keys):
    """<t|U|s> = perm(U[t-rows, s-columns]) / sqrt(prod t_k!) for collision-free s."""
    occupied = [mode for mode, n in enumerate(input_state) if n]
    amplitudes = []
    for key in output_keys:
        rows = [mode for mode, n in enumerate(key) for _ in range(n)]
        normalization = math.sqrt(math.prod(math.factorial(n) for n in key))
        amplitudes.append(_permanent(unitary[np.ix_(rows, occupied)]) / normalization)
    return np.array(amplitudes)


def test_spaced_input_state():
    assert spaced_input_state(4, 2) == (1, 0, 1, 0)
    assert spaced_input_state(4, 3) == (1, 1, 1, 0)
    assert spaced_input_state(5, 3) == (1, 1, 0, 1, 0)
    with pytest.raises(ValueError, match="at least 2 photons"):
        spaced_input_state(4, 1)
    with pytest.raises(ValueError, match="collision-free"):
        spaced_input_state(3, 4)


@pytest.mark.parametrize("name", PHOTONIC_ARCHITECTURES)
@pytest.mark.parametrize("num_layers", [1, 2])
def test_amplitudes_match_permanent_oracle(name, num_layers):
    num_features, num_photons = 4, 2
    encoding = _encoding(name, num_features, num_photons, num_layers, 3)
    assert encoding.num_modes == num_features + 1
    features = np.random.default_rng(0).uniform(-1.5, 1.5, size=(3, num_features))

    states = photonic_states(encoding, features).numpy()
    unitaries = _oracle_unitaries(name, num_features, num_layers, 3, features)
    keys = [tuple(int(n) for n in row) for row in encoding.occupations.tolist()]
    for state, unitary in zip(states, unitaries):
        np.testing.assert_allclose(
            state, _oracle_amplitudes(unitary, encoding.input_state, keys), atol=1e-12
        )


def test_reference_mode_breaks_the_global_phase_invariance():
    """Shifting all features of one point by c must change the kernels."""
    features = np.random.default_rng(6).uniform(-1.5, 1.5, size=(8, 5))
    shifted = features.copy()
    shifted[0] += 0.7
    for name in PHOTONIC_ARCHITECTURES:
        encoding = _encoding(name, 5, 3, 2, 0)
        for spec in (KernelSpec("FQK"), KernelSpec("PQK", "gaussian", "C12")):
            grams = [
                gram_matrix(
                    spec,
                    {"gamma": 1.0},
                    embed(spec, encoding, x),
                    embed(spec, encoding, x),
                )
                for x in (features, shifted)
            ]
            assert np.abs(grams[0] - grams[1]).max() > 1e-3, (name, spec)
        assert encoding.num_modes == 6


def test_fidelity_gram_is_a_valid_kernel():
    encoding = _encoding("PhotonicMesh", 5, 3, 2, 0)
    features = np.random.default_rng(1).uniform(-1.5, 1.5, size=(40, 5))
    spec = KernelSpec("FQK")
    gram = gram_matrix(
        spec, {}, embed(spec, encoding, features), embed(spec, encoding, features)
    )

    np.testing.assert_allclose(np.diag(gram), 1.0, atol=1e-12)
    np.testing.assert_allclose(gram, gram.T, atol=1e-12)
    assert np.linalg.eigvalsh(gram).min() > -1e-10
    assert np.all(gram <= 1.0 + 1e-12)


def test_layers_and_seed_change_the_kernel():
    features = np.random.default_rng(2).uniform(-1.5, 1.5, size=(6, 4))

    def states(num_layers, seed):
        return photonic_states(
            _encoding("PhotonicMesh", 4, 2, num_layers, seed), features
        )

    assert torch.allclose(states(1, 0), states(1, 0))
    assert not torch.allclose(states(1, 0), states(1, 1))
    assert states(1, 0).shape == states(2, 0).shape
    assert not torch.allclose(states(1, 0), states(2, 0))


def test_click_features_against_fock_probabilities():
    encoding = _encoding("PhotonicBeamSplitter", 4, 3, 1, 0)
    num_modes = encoding.num_modes
    features = np.random.default_rng(3).uniform(-1.5, 1.5, size=(5, 4))
    states = photonic_states(encoding, features)
    probabilities = (states.abs() ** 2).numpy()
    keys = encoding.occupations.numpy()

    one_body = photonic_features(states, encoding, "C1")
    both = photonic_features(states, encoding, "C12")

    num_pairs = num_modes * (num_modes - 1) // 2
    assert one_body.shape == (5, num_modes)
    assert both.shape == (5, num_modes + num_pairs)
    np.testing.assert_allclose(both[:, :num_modes], one_body)
    for mode in range(num_modes):
        np.testing.assert_allclose(
            one_body[:, mode], probabilities[:, keys[:, mode] > 0].sum(1)
        )
    pair_index = num_modes
    for first, second in itertools.combinations(range(num_modes), 2):
        mask = (keys[:, first] > 0) & (keys[:, second] > 0)
        np.testing.assert_allclose(both[:, pair_index], probabilities[:, mask].sum(1))
        pair_index += 1
    # Three photons always light at least one mode and at most three.
    assert np.all(one_body.sum(1) >= 1.0 - 1e-12)
    assert np.all(one_body.sum(1) <= 3.0 + 1e-12)


def test_click_features_need_two_photon_interference():
    """With bunching, P(n_k >= 1) differs from the distinguishable-photon value."""
    encoding = _encoding("PhotonicMesh", 4, 2, 1, 0)
    features = np.random.default_rng(4).uniform(-1.5, 1.5, size=(4, 4))
    clicks = photonic_features(photonic_states(encoding, features), encoding, "C1")
    unitaries = _oracle_unitaries("PhotonicMesh", 4, 1, 0, features)
    occupied = [mode for mode, n in enumerate(encoding.input_state) if n]
    distinguishable = np.array(
        [
            [
                1 - np.prod([1 - abs(u[mode, s]) ** 2 for s in occupied])
                for mode in range(encoding.num_modes)
            ]
            for u in unitaries
        ]
    )
    assert np.abs(clicks - distinguishable).max() > 1e-3


def test_photon_number_features_against_fock_moments():
    encoding = _encoding("PhotonicBeamSplitter", 4, 3, 2, 0)
    num_modes = encoding.num_modes
    features = np.random.default_rng(7).uniform(-1.5, 1.5, size=(5, 4))
    states = photonic_states(encoding, features)
    probabilities = (states.abs() ** 2).numpy()
    occupations = encoding.occupations.numpy().astype(float)

    means = photonic_features(states, encoding, "N1")
    moments = photonic_features(states, encoding, "N12")

    pairs = list(itertools.combinations(range(num_modes), 2))
    assert means.shape == (5, num_modes)
    assert moments.shape == (5, num_modes + len(pairs))
    np.testing.assert_allclose(means, probabilities @ occupations, atol=1e-12)
    np.testing.assert_allclose(moments[:, :num_modes], means)
    expected_pairs = np.stack(
        [
            probabilities @ (occupations[:, first] * occupations[:, second])
            for first, second in pairs
        ],
        axis=1,
    )
    np.testing.assert_allclose(moments[:, num_modes:], expected_pairs, atol=1e-12)
    # Photon-number conservation: the mean photon numbers add up to n.
    np.testing.assert_allclose(means.sum(1), 3.0, atol=1e-12)


def test_mean_photon_numbers_carry_no_interference():
    """<n_k> equals the distinguishable-photon value, so N1 is the no-interference control."""
    encoding = _encoding("PhotonicMesh", 4, 2, 1, 0)
    features = np.random.default_rng(4).uniform(-1.5, 1.5, size=(4, 4))
    means = photonic_features(photonic_states(encoding, features), encoding, "N1")
    unitaries = _oracle_unitaries("PhotonicMesh", 4, 1, 0, features)
    occupied = [mode for mode, n in enumerate(encoding.input_state) if n]
    distinguishable = np.array(
        [
            [
                sum(abs(u[mode, s]) ** 2 for s in occupied)
                for mode in range(encoding.num_modes)
            ]
            for u in unitaries
        ]
    )
    np.testing.assert_allclose(means, distinguishable, atol=1e-12)


def test_two_photon_coincidences_equal_number_correlations():
    """With two photons, modes k and l both click exactly when each holds one photon."""
    encoding = _encoding("PhotonicMesh", 4, 2, 2, 1)
    num_modes = encoding.num_modes
    features = np.random.default_rng(8).uniform(-1.5, 1.5, size=(5, 4))
    states = photonic_states(encoding, features)

    clicks = photonic_features(states, encoding, "C12")
    numbers = photonic_features(states, encoding, "N12")

    np.testing.assert_allclose(
        clicks[:, num_modes:], numbers[:, num_modes:], atol=1e-12
    )
    # One-body parts differ by the bunching probability: <n_k> - P(n_k >= 1)
    # = P(n_k = 2) for two photons.
    assert np.abs(clicks[:, :num_modes] - numbers[:, :num_modes]).max() > 1e-3


def test_two_body_measurements_are_the_two_mode_part_of_the_full_ones():
    encoding = _encoding("PhotonicBeamSplitter", 4, 3, 2, 3)
    num_modes = encoding.num_modes
    features = np.random.default_rng(9).uniform(-1.5, 1.5, size=(6, 4))
    states = photonic_states(encoding, features)
    pairs = num_modes * (num_modes - 1) // 2
    for two_body, full in (("C2", "C12"), ("N2", "N12")):
        tail = photonic_features(states, encoding, full)[:, num_modes:]
        values = photonic_features(states, encoding, two_body)
        assert values.shape == (6, pairs)
        np.testing.assert_allclose(values, tail, atol=1e-14)


def test_photonic_pqk_gram_and_measurement_checks():
    encoding = _encoding("PhotonicMesh", 4, 2, 1, 0)
    features = np.random.default_rng(5).uniform(-1.5, 1.5, size=(10, 4))
    spec = KernelSpec("PQK", "gaussian", "C12")
    embedded = embed(spec, encoding, features)
    gram = gram_matrix(spec, {"gamma": 2.0}, embedded, embedded)
    np.testing.assert_allclose(np.diag(gram), 1.0)
    assert embedded.shape == (10, 5 + 10)

    with pytest.raises(ValueError, match="photonic measurements"):
        embed(KernelSpec("PQK", "gaussian", "XYZ1"), encoding, features)


def _photonic_config(name: str) -> dict:
    from common import load_project_defaults

    from runtime_lib.config import deep_update, load_config
    from runtime_lib.dtypes import resolve_config_dtypes

    overlay = load_config(PROJECT_DIR / "configs" / name)
    return resolve_config_dtypes(deep_update(load_project_defaults(), overlay))


def test_photonic_study_ids_and_grid_checks():
    from lib.hpo import StudySpec
    from lib.runner import enumerate_studies, placeholder_dataset, planned_study_count

    cfg = _photonic_config("photonic_grid_reduced_merlin.json")
    assert planned_study_count(cfg) == 288
    friedman = placeholder_dataset({"family": "friedman", "variable": 5})
    placeholder_ids = {study.study_id for study in enumerate_studies(cfg, [friedman])}
    # Five features: five phase modes plus the reference mode.
    assert "friedman_5|KRR|FQK|PhotonicMesh|m6_l2_n3" in placeholder_ids
    assert (
        "friedman_5|SVR|PQK|gaussian|C12|PhotonicBeamSplitter|m6_l4_n2"
        in placeholder_ids
    )

    missing_photons = dict(cfg)
    del missing_photons["num_photons"]
    with pytest.raises(ValueError, match="num_photons"):
        planned_study_count(missing_photons)
    pauli_on_photonic = dict(
        cfg,
        kernels=[{"family": "PQK", "outer_kernel": "gaussian", "measurement": "XYZ1"}],
    )
    with pytest.raises(ValueError, match="does not fit circuit"):
        planned_study_count(pauli_on_photonic)
    with pytest.raises(ValueError, match="needs num_photons"):
        StudySpec(None, "PhotonicMesh", 1, 6, KernelSpec("FQK"), "KRR")
    with pytest.raises(ValueError, match="only defined for photonic"):
        StudySpec(None, "YZ_CX", 1, 5, KernelSpec("FQK"), "KRR", num_photons=2)


def test_photon_numbers_above_the_mode_count_are_not_enumerated():
    from lib.runner import (
        enumerate_studies,
        oversized_photon_counts,
        placeholder_dataset,
    )

    cfg = _photonic_config("photonic_grid_original_merlin.json")
    datasets = [
        placeholder_dataset({"family": "qfmnist", "variable": width})
        for width in (2, 3, 4)
    ]
    photons_by_dataset: dict[str, set] = {}
    for study in enumerate_studies(cfg, datasets):
        photons_by_dataset.setdefault(study.dataset.name, set()).add(study.num_photons)

    # d features use d + 1 modes; a collision-free input needs n <= d + 1.
    assert photons_by_dataset == {
        "qfmnist_2": {2, 3},
        "qfmnist_3": {2, 3, 4},
        "qfmnist_4": {2, 3, 4, 5},
    }
    assert oversized_photon_counts(cfg, datasets) == [
        ("qfmnist_2", 4),
        ("qfmnist_2", 5),
        ("qfmnist_3", 5),
    ]
    friedman = placeholder_dataset({"family": "friedman", "variable": 5})
    full_ids = {study.study_id for study in enumerate_studies(cfg, [friedman])}
    assert "friedman_5|KRR|PQK|gaussian|N12|PhotonicMesh|m6_l8_n5" in full_ids
    assert "friedman_5|SVR|PQK|gaussian|N1|PhotonicBeamSplitter|m6_l3_n4" in full_ids


def test_architecture_tuned_photonic_studies_keep_the_mode_count():
    from lib.hpo import StudySpec
    from lib.runner import (
        enumerate_studies,
        oversized_photon_counts,
        placeholder_dataset,
    )

    cfg = _photonic_config("photonic_importance_merlin.json")
    friedman = placeholder_dataset({"family": "friedman", "variable": 5})
    studies = enumerate_studies(cfg, [friedman])
    # 2 methods x 2 architectures x 5 kernels, one study each.
    assert len(studies) == 20
    assert {(s.num_qubits, s.num_layers, s.num_photons) for s in studies} == {
        (6, None, None)
    }
    assert "friedman_5|SVR|PQK|gaussian|N12|PhotonicMesh|arch-tuned" in {
        s.study_id for s in studies
    }
    assert oversized_photon_counts(cfg, [friedman]) == []
    with pytest.raises(ValueError, match="must not be fixed"):
        StudySpec(
            None,
            "PhotonicMesh",
            None,
            6,
            KernelSpec("FQK"),
            "KRR",
            tune_architecture=True,
            num_photons=2,
        )
    with pytest.raises(ValueError, match="keeps its mode count"):
        StudySpec(
            None,
            "PhotonicMesh",
            None,
            None,
            KernelSpec("FQK"),
            "KRR",
            tune_architecture=True,
        )


def test_tiny_photonic_run(tmp_path):
    """Two trials of the smoke config: rows are photonic, finite and complete."""
    import json

    from common import REPO_ROOT
    from lib import runner

    cfg = _photonic_config("photonic_smoke_merlin.json")
    cfg["data_root"] = str(REPO_ROOT / "data")
    cfg["hpo"]["n_trials"] = 2
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    runner.train_and_evaluate(cfg, run_dir)

    status = json.loads((run_dir / "run_status.json").read_text(encoding="utf-8"))
    assert status["status"] == "COMPLETED"
    rows = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["studies"]
    assert len(rows) == 6
    for row in rows:
        assert row["circuit"] == "PhotonicMesh"
        assert row["num_photons"] == 2
        assert row["num_qubits"] == row["num_features"] + 1
        primary = (
            row["roc_auc_test"] if row["task"] == "classification" else row["mse_test"]
        )
        assert np.isfinite(primary)
        assert 0.0 <= row["gram_train_offdiag_mean"] <= 1.0


def test_inconsistent_sizes_fail():
    with pytest.raises(ValueError, match="num_modes"):
        build_photonic_encoding("PhotonicMesh", 4, 2, 4, 1, 0)
    with pytest.raises(ValueError, match="Unknown photonic architecture"):
        build_photonic_encoding("PhotonicRing", 5, 2, 4, 1, 0)
    encoding = _encoding("PhotonicMesh", 4, 2, 1, 0)
    with pytest.raises(ValueError, match="Expected features"):
        photonic_states(encoding, np.zeros((3, 5)))
