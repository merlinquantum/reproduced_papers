from __future__ import annotations

import numpy as np
import pytest
from lib import cluster_ising


@pytest.mark.parametrize("h1,h2", [(0.5, 0.3), (1.2, -0.5)])
def test_dmrg_matches_exact_diagonalization(h1, h2):
    exact = np.linalg.eigvalsh(cluster_ising.dense_hamiltonian(10, h1, h2))[0]
    _, energy = cluster_ising.ground_state(10, h1, h2, max_bond=40)
    assert energy == pytest.approx(exact, abs=1e-8)


def test_phase_labels_at_h2_zero():
    spt_state, _ = cluster_ising.ground_state(24, 0.3, 0.0, max_bond=32)
    trivial_state, _ = cluster_ising.ground_state(24, 1.6, 0.0, max_bond=32)
    assert cluster_ising.phase_label(spt_state, 11, 0.2) == 1
    assert cluster_ising.phase_label(trivial_state, 11, 0.2) == 0
