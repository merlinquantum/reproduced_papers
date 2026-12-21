"""Tests for the ported Generator / Discriminator and post-processing."""

from __future__ import annotations

import pytest
import torch
from lib.models import Discriminator, Generator, gradient_penalty_fn, postprocess

Z_DIM = 8
N_NODES = 9
N_ATOMS = 5  # 4 heavy atom types + PAD, as in QM9 sparse datasets
N_BONDS = 5  # no-bond + 4 bond types


@pytest.fixture
def generator():
    return Generator([128, 256, 512], Z_DIM, N_NODES, N_BONDS, N_ATOMS, 0.0)


@pytest.fixture
def discriminator():
    return Discriminator(
        ([[128, 64], 128, [128, 64]]), N_ATOMS, N_BONDS - 1, dropout_rate=0.0
    )


def test_generator_output_shapes(generator):
    z = torch.randn(4, Z_DIM)
    edges_logits, nodes_logits = generator(z)
    assert edges_logits.shape == (4, N_NODES, N_NODES, N_BONDS)
    assert nodes_logits.shape == (4, N_NODES, N_ATOMS)
    # Symmetry lives in the (B, edges, V, V) view: swap the two vertex axes.
    pre = edges_logits.permute(0, 3, 1, 2)
    assert torch.allclose(pre, pre.permute(0, 1, 3, 2), atol=1e-5)


def test_discriminator_forward(discriminator):
    a = torch.randint(0, N_BONDS, (4, N_NODES, N_NODES))
    x = torch.randint(0, N_ATOMS, (4, N_NODES))
    a_tensor = torch.nn.functional.one_hot(a, N_BONDS).float()
    x_tensor = torch.nn.functional.one_hot(x, N_ATOMS).float()
    logits, features = discriminator(a_tensor, None, x_tensor)
    assert logits.shape == (4, 1)
    assert features.shape == (4, 64)  # linear_dim[-1] of the default d_conv_dim


def test_classical_reward_network_forward(discriminator):
    """The classical reward V is a Discriminator with sigmoid activation."""
    x_tensor = torch.rand(4, N_NODES, N_ATOMS)
    a_tensor = torch.zeros(4, N_NODES, N_NODES, N_BONDS)
    a_tensor[..., 0] = 1.0
    out, _ = discriminator(a_tensor, None, x_tensor, torch.sigmoid)
    assert out.shape == (4, 1)
    assert (out >= 0).all() and (out <= 1).all()


def test_postprocess_softmax():
    e = torch.randn(2, N_NODES, N_NODES, N_BONDS)
    n = torch.randn(2, N_NODES, N_ATOMS)
    (e_soft, n_soft) = postprocess((e, n), "softmax")
    assert torch.allclose(e_soft.sum(-1), torch.ones(2, N_NODES, N_NODES), atol=1e-5)


def test_gradient_penalty():
    device = torch.device("cpu")
    x = torch.randn(4, 6, requires_grad=True)
    y = (x**2).sum(dim=1)
    gp = gradient_penalty_fn(device, y, x)
    assert gp.ndim == 0
    assert torch.isfinite(gp)
