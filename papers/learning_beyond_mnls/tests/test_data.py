"""Required generator properties of the synthetic signal models S1 and S5."""

from __future__ import annotations

import numpy as np
import pytest
from common import PROJECT_DIR  # noqa: F401  (puts the repo on sys.path)
from learning_beyond_mnls.lib import analysis, data
from learning_beyond_mnls.lib.seeding import stream

BASE = {
    "d": 1,
    "p": 40,
    "M": 12,
    "n_test": 50,
    "target": "dense",
    "include_constant": False,
}


def test_shapes_and_dtypes():
    ds = data.generate_fourier_dataset(BASE, 7, ("t", 0))
    assert ds["X_train"].shape == (12, 1) and ds["X_train"].dtype == np.float64
    assert ds["Phi_train"].shape == (12, 80)
    assert ds["y_train"].shape == (12,)
    assert ds["Phi_test"].shape == (50, 80)
    assert ds["beta_star"].shape == (80,)


def test_same_seed_gives_identical_arrays():
    a = data.generate_fourier_dataset(BASE, 7, ("t", 0))
    b = data.generate_fourier_dataset(BASE, 7, ("t", 0))
    for key in ("X_train", "Phi_train", "y_train", "X_test", "beta_star"):
        assert np.array_equal(a[key], b[key])


def test_adding_grid_point_does_not_change_existing_draws():
    before = [stream(3, "data", "e3", M, 0).uniform(size=4) for M in (5, 10)]
    after = [stream(3, "data", "e3", M, 0).uniform(size=4) for M in (5, 7, 10)]
    assert np.array_equal(before[0], after[0]) and np.array_equal(before[1], after[2])


def test_data_and_model_streams_differ():
    assert not np.array_equal(
        stream(1, "data", "x").uniform(size=3), stream(1, "model", "x").uniform(size=3)
    )


def test_inputs_in_domain():
    X = data.sample_inputs(np.random.default_rng(0), 10000, 3)
    assert X.min() >= 0.0 and X.max() < 2 * np.pi


@pytest.mark.parametrize("d,L", [(1, 5), (2, 3), (3, 2)])
def test_spectrum_integer_distinct_nonzero_one_per_pair(d, L):
    omegas = data.integer_spectrum(d, L=L)
    assert omegas.dtype == np.int64
    assert omegas.shape == (((2 * L + 1) ** d - 1) // 2, d)
    rows = {tuple(w) for w in omegas}
    assert len(rows) == len(omegas)
    assert all(any(w) for w in rows)
    assert all(tuple(-np.array(w)) not in rows for w in rows)


def test_spectrum_p_form():
    assert np.array_equal(data.integer_spectrum(1, p=4)[:, 0], [1, 2, 3, 4])
    with pytest.raises(ValueError):
        data.integer_spectrum(2, p=4)


def test_kernel_unit_diagonal_and_offdiagonal_second_moment():
    p, M = 50, 60
    omegas = data.integer_spectrum(1, p=p)
    X = data.sample_inputs(np.random.default_rng(1), M, 1)
    K = data.fourier_features(X, omegas) @ data.fourier_features(X, omegas).T
    assert np.max(np.abs(np.diag(K) - 1.0)) < 1e-12
    off = K[~np.eye(M, dtype=bool)]
    # Off-diagonal pairs are not independent; use many independent draws instead.
    values = []
    for seed in range(400):
        x = data.sample_inputs(np.random.default_rng(100 + seed), 2, 1)
        phi = data.fourier_features(x, omegas)
        values.append((phi[0] @ phi[1]) ** 2)
    values = np.array(values)
    assert abs(values.mean() - 1 / (2 * p)) < 3 * values.std(ddof=1) / np.sqrt(
        values.size
    )
    assert off.size == M * (M - 1)


def test_feature_second_moment_matrix_is_identity_over_2p():
    p = 6
    omegas = data.integer_spectrum(1, p=p)
    X = data.sample_inputs(np.random.default_rng(2), 200000, 1)
    Phi = data.fourier_features(X, omegas)
    second = Phi.T @ Phi / X.shape[0]
    # Each entry is a mean of terms bounded by 1/p with sd <= 1/(2p); allow 6 Monte Carlo SE.
    assert np.max(np.abs(second - np.eye(2 * p) / (2 * p))) < 6 / (
        2 * p * np.sqrt(X.shape[0])
    )


@pytest.mark.parametrize("variant,sparsity", [("dense", None), ("sparse", 5)])
def test_target_sup_at_most_one(variant, sparsity):
    p = 30
    omegas = data.integer_spectrum(1, p=p)
    for seed in range(5):
        beta = data.random_target_coefficients(
            np.random.default_rng(seed), 2 * p, variant, sparsity
        )
        assert np.abs(beta).sum() <= np.sqrt(p) * (1 + 1e-12)
        grid = analysis.fourier_grid_values(omegas, beta, False, 1024)
        assert np.max(np.abs(grid)) <= 1.0 + 1e-12
    if variant == "sparse":
        assert np.count_nonzero(beta) == sparsity


def test_constant_feature_convention():
    omegas = data.integer_spectrum(1, p=4)
    Phi = data.fourier_features(np.zeros((1, 1)), omegas, include_constant=True)
    assert Phi.shape == (1, 9)
    assert np.isclose(Phi[0, 0], 0.5)


def test_thm6_sigma_and_coefficients():
    assert np.isclose(data.thm6_sigma(1, 8, 1.0), 1 / np.log(8))
    with pytest.raises(ValueError):
        data.thm6_sigma(1, 1, 1.0)
    beta = data.thm6_coefficients(np.random.default_rng(0), 100, 0.2)
    assert beta.shape == (200,) and np.max(np.abs(beta)) <= 0.2


def test_build_dataloader_one_batch():
    cfg = {"seed": 42, "data": {**BASE, "batch_size": 4, "repetition": 0}}
    batch = next(iter(data.build_dataloader(cfg, "train")))
    assert batch[0].shape == (4, 1)
    assert batch[1].shape == (4, 80)
    assert batch[2].shape == (4,)
    test_batch = next(iter(data.build_dataloader(cfg, "test")))
    assert test_batch[0].shape == (4, 1)


def test_missing_config_key_fails_clearly():
    with pytest.raises(KeyError):
        data.generate_fourier_dataset(
            {k: v for k, v in BASE.items() if k != "M"}, 1, ("t",)
        )
