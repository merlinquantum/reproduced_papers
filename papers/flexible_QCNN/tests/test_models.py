from __future__ import annotations

import torch
from common import load_runtime_ready_config
from lib.data import load_split
from lib.models import ConvPoolNet
from torch.nn import functional as F


def _conv_gradient_norm(activation: str, seed: int, images, targets) -> float:
    torch.manual_seed(seed)
    model = ConvPoolNet(4, 2, 1, 2, 1, 2, activation=activation, bias=True).double()
    F.cross_entropy(model(images), targets).backward()
    return model.conv.weight.grad.norm().item()


def test_leaky_relu_baseline_trains_where_relu_is_dead_at_initialisation():
    # Seed 0 draws a negative conv bias that outweighs every 2x2 patch of the
    # unit-norm images, so ReLU passes no gradient to the conv layer.
    cfg = load_runtime_ready_config()
    cfg["dataset"]["classes"] = [6, 9]
    images, targets = load_split(cfg, "train", 0)
    images, targets = images[:512], targets[:512]
    assert _conv_gradient_norm("relu", 0, images, targets) == 0.0
    assert _conv_gradient_norm("leaky_relu", 0, images, targets) > 0.0
