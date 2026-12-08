"""TBU mesh: parameter counts (Eq. 13, Fig. 2 legends) and the reference layer layout."""

from __future__ import annotations

import math

import pytest
import torch
from lib.mesh import (
    angles_from_embedding,
    full_unitary,
    n_circuit_parameters,
    n_tbu,
    occupied_columns,
    propagate_columns,
)


def eq13_n_tbu(n_modes: int, depth: int) -> float:
    if n_modes % 2 == 0 and depth % 2 == 1:
        return depth / 2 * (n_modes - 1) + 0.5
    return depth / 2 * (n_modes - 1)


@pytest.mark.parametrize("n_modes", range(3, 13))
@pytest.mark.parametrize("depth", range(1, 13))
def test_tbu_count_matches_eq13(n_modes, depth):
    assert n_tbu(n_modes, depth) == eq13_n_tbu(n_modes, depth)


@pytest.mark.parametrize(("n_modes", "expected"), [(6, 30), (11, 110), (12, 132)])
def test_circuit_parameters_match_fig2(n_modes, expected):
    assert n_circuit_parameters(n_modes, n_modes) == expected


def _reference_unitary(theta, phi, n_modes, depth):
    """Transcription of the reference ``apply_depth_layer_batch`` / ``batch_block_diag``."""
    blocks = torch.zeros((theta.shape[0], 2, 2), dtype=torch.complex128)
    blocks[:, 0, 0] = torch.exp(1j * phi) * torch.cos(theta)
    blocks[:, 0, 1] = -torch.sin(theta)
    blocks[:, 1, 0] = torch.exp(1j * phi) * torch.sin(theta)
    blocks[:, 1, 1] = torch.cos(theta)
    unitary = torch.eye(n_modes, dtype=torch.complex128)
    used = 0
    for layer in range(depth):
        if n_modes % 2 == 0:
            if layer % 2 == 0 or n_modes == 2:
                count, offset = n_modes // 2, 0
            else:
                count, offset = (n_modes - 2) // 2, 1
        else:
            count, offset = n_modes // 2, 0 if layer % 2 == 0 else 1
        layer_matrix = torch.eye(n_modes, dtype=torch.complex128)
        for i in range(count):
            index = offset + 2 * i
            layer_matrix[index : index + 2, index : index + 2] = blocks[used + i]
        unitary = layer_matrix @ unitary
        used += count
    return unitary


@pytest.mark.parametrize(
    ("n_modes", "depth"), [(2, 3), (5, 5), (6, 6), (7, 4), (12, 12)]
)
def test_mesh_matches_reference_layout(n_modes, depth):
    generator = torch.Generator().manual_seed(n_modes * 100 + depth)
    embedding = torch.rand(
        n_circuit_parameters(n_modes, depth), generator=generator, dtype=torch.float64
    )
    theta, phi = angles_from_embedding(embedding)
    ours = full_unitary(theta, phi, n_modes, depth)
    reference = _reference_unitary(theta, phi, n_modes, depth)
    assert torch.allclose(ours, reference, atol=1e-12)
    identity = torch.eye(n_modes, dtype=torch.complex128)
    assert torch.allclose(ours.conj().T @ ours, identity, atol=1e-12)


def test_angle_ranges_follow_paper():
    theta, phi = angles_from_embedding(
        torch.tensor([1.0, 1.0, 0.5, 0.25], dtype=torch.float64)
    )
    assert torch.allclose(
        theta, torch.tensor([math.pi / 2, math.pi / 4], dtype=torch.float64)
    )
    assert torch.allclose(
        phi, torch.tensor([2 * math.pi, math.pi / 2], dtype=torch.float64)
    )


def test_batched_columns_match_full_unitary():
    generator = torch.Generator().manual_seed(3)
    embedding = torch.rand(
        4, n_circuit_parameters(6, 6), generator=generator, dtype=torch.float64
    )
    theta, phi = angles_from_embedding(embedding)
    columns = occupied_columns(6, 3, dtype=torch.complex128, device="cpu")
    block = propagate_columns(theta, phi, 6, 6, columns)
    for sample in range(4):
        unitary = full_unitary(theta[sample], phi[sample], 6, 6)
        assert torch.allclose(block[sample], unitary[:, :3], atol=1e-12)


def test_tbu_loss_scales_every_element():
    theta, phi = angles_from_embedding(
        torch.rand(n_circuit_parameters(4, 4), dtype=torch.float64)
    )
    columns = occupied_columns(4, 1, dtype=torch.complex128, device="cpu")
    lossless = propagate_columns(theta, phi, 4, 4, columns)
    lossy = propagate_columns(theta, phi, 4, 4, columns, tbu_amplitude=0.9)
    assert lossy.abs().pow(2).sum() < lossless.abs().pow(2).sum()
