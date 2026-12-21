"""Prior arms and the no-prior arm must see the same minibatch order (pairing fix).

Before 2026-12-09 the prior-gradient reachability check drew one batch from the
training loader, which advanced its seeded generator in prior arms only. These
tests pin the fixed behaviour and the opt-in historical behaviour.
"""

from __future__ import annotations

import copy

import torch
from lib.models import KoopmanAE1D
from lib.training import reachability_batch, train_predictor
from torch.utils.data import DataLoader, TensorDataset

N_SPACE = 16
LOSS_CFG = {
    "prior_variant": "code",
    "rollout_steps": 2,
    "target_bins": 8,
    "temperature": 1.0,
    "detach_prior_input": False,
    "soft_hist_bandwidth_bins": 1.0,
    "soft_hist_max_values": None,
    "mmd_bandwidth_bins": 2.0,
    "peak_threshold": 0.02,
    "lambda_kl": 0.0,
    "lambda_mmd": 0.0,
    "lambda_peak": 0.0,
    "lambda_unitary": 0.0,
}
TRAINING_CFG = {
    "epochs": 2,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "scheduler_step": 10,
    "scheduler_gamma": 0.5,
    "log_every_batches": 100,
}


def _loader(seed: int = 3) -> DataLoader:
    data = torch.randn(40, N_SPACE, generator=torch.Generator().manual_seed(0))
    dataset = TensorDataset(data[:-1], data[1:])
    return DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )


def _epoch_inputs(loader: DataLoader) -> list[torch.Tensor]:
    return [inputs for inputs, _ in loader]


def test_reachability_batch_keeps_data_order():
    reference = _loader()
    loader = _loader()
    first = reachability_batch(loader, advance_loader=False)
    epoch_reference, epoch_after = _epoch_inputs(reference), _epoch_inputs(loader)
    assert torch.equal(first, epoch_reference[0])
    assert all(torch.equal(a, b) for a, b in zip(epoch_reference, epoch_after))


def test_historical_reachability_draw_shifts_data_order():
    reference = _loader()
    loader = _loader()
    reachability_batch(loader, advance_loader=True)
    assert not torch.equal(_epoch_inputs(reference)[0], _epoch_inputs(loader)[0])


def _train(prior: bool, advance_loader: bool | None) -> dict[str, torch.Tensor]:
    # Encoder/decoder layers draw from the global RNG, as in the runner.
    torch.manual_seed(0)
    model = KoopmanAE1D(N_SPACE, 24, 8, torch.Generator().manual_seed(0))
    training_cfg = dict(TRAINING_CFG)
    if advance_loader is not None:
        training_cfg["reachability_advances_loader"] = advance_loader
    prior_probs = torch.full((32,), 1 / 32) if prior else None
    train_predictor(
        model,
        _loader(),
        _loader(),
        prior_probs,
        torch.linspace(-3, 3, 32),
        training_cfg,
        LOSS_CFG,
        torch.device("cpu"),
    )
    return copy.deepcopy(model.state_dict())


def test_zero_weight_prior_arm_matches_no_prior_arm_exactly():
    # With all prior weights at 0 a prior arm differs from the no-prior arm only
    # through its data order, so identical weights prove the orders are paired.
    no_prior = _train(prior=False, advance_loader=None)
    paired = _train(prior=True, advance_loader=False)
    historical = _train(prior=True, advance_loader=True)
    assert all(torch.equal(no_prior[k], paired[k]) for k in no_prior)
    assert not all(torch.equal(no_prior[k], historical[k]) for k in no_prior)


def test_prior_arm_requires_explicit_data_order_flag():
    import pytest

    with pytest.raises(ValueError, match="reachability_advances_loader"):
        _train(prior=True, advance_loader=None)
