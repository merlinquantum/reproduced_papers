from __future__ import annotations

import pytest
from common import PROJECT_DIR  # noqa: F401
from multiphoton_qml_scaling.lib import capacity


def test_eq6_reproduces_paper_plateaus():
    assert [capacity.eq6_maximal_rank(6, n, 1) for n in range(1, 6)] == [
        10,
        18,
        24,
        28,
        30,
    ]
    assert [capacity.eq6_maximal_rank(6, 2, L) for L in (1, 2, 3)] == [18, 31, 35]


def test_eq7_critical_sizes():
    assert capacity.eq7_critical_data_size(10, 1) == 10
    assert capacity.eq7_critical_data_size(10, 9) == 2
    assert capacity.eq7_critical_data_size(5, 2) == 3


@pytest.mark.parametrize("n_modes", [3, 4])
def test_maximal_rank_matches_eq6_on_small_grid(n_modes):
    for n_photons in range(1, n_modes):
        for n_data in range(1, n_modes + 2):
            rank, spectrum = capacity.maximal_dqfim_rank(
                n_modes, n_photons, n_data, seed=0, threshold=1e-10
            )
            assert rank == capacity.eq6_maximal_rank(n_modes, n_photons, n_data), (
                n_modes,
                n_photons,
                n_data,
            )


def test_deep_random_circuit_reaches_maximal_rank():
    for n_photons, n_data in [(1, 1), (2, 1), (2, 2)]:
        maximal, _ = capacity.maximal_dqfim_rank(
            4, n_photons, n_data, seed=0, threshold=1e-10
        )
        circuit, _ = capacity.circuit_dqfim_rank(
            4, n_photons, n_mzis=20, n_data=n_data, seed=0, threshold=1e-10
        )
        assert circuit == maximal


def test_shallow_circuit_rank_is_bounded_by_parameters():
    rank, _ = capacity.circuit_dqfim_rank(
        6, 2, n_mzis=2, n_data=1, seed=0, threshold=1e-10
    )
    assert rank <= 4
