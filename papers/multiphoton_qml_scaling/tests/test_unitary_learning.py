from __future__ import annotations

import numpy as np
import torch
from common import PROJECT_DIR  # noqa: F401
from multiphoton_qml_scaling.lib import unitary_learning as ul
from multiphoton_qml_scaling.lib.photonics import (
    COMPLEX_DTYPE,
    clements_mode_pairs,
    mzi_mesh_unitary,
)


def test_closeness_eq8_ignores_phases_and_permutations():
    phases = np.diag(np.exp(1j * np.array([0.3, -1.0, 2.0, 0.5, 1.4])))
    permutation = np.eye(5)[[2, 0, 1, 4, 3]]
    composite = phases @ permutation
    assert abs(ul.closeness_eq8(composite)) < 1e-12
    assert ul.closeness_identity_permutation(composite) > 0.5


def test_training_inputs():
    assert ul.rolled_training_inputs(5, 2, 2) == [(1, 1, 0, 0, 0), (0, 0, 1, 1, 0)]
    assert ul.hardware_training_inputs(5, 2, 2) == [(0, 1, 1, 0, 0), (0, 0, 0, 1, 1)]
    assert ul.hardware_training_inputs(5, 1, 4) == [
        (0, 1, 0, 0, 0),
        (0, 0, 1, 0, 0),
        (0, 0, 0, 1, 0),
        (0, 0, 0, 0, 1),
    ]


def test_losses_vanish_when_mesh_inverts_target():
    pairs = clements_mode_pairs(5)
    solution = torch.randn(
        20, generator=torch.Generator().manual_seed(3), dtype=torch.float64
    )
    mesh = mzi_mesh_unitary(5, pairs, solution[10:], solution[:10])
    for loss_name in ("hamming", "infidelity"):
        problem = ul.UnitaryLearningProblem(
            n_modes=5,
            target=mesh.conj().T.to(COMPLEX_DTYPE),
            mode_pairs=pairs,
            inputs=ul.rolled_training_inputs(5, 2, 2),
            loss_name=loss_name,
        )
        assert problem.loss(solution).item() < 1e-12
        assert ul.evaluate(problem, solution)["closeness_eq8"] < 1e-12
