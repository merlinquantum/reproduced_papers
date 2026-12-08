"""Loss definitions and the training loop on a tiny model."""

from __future__ import annotations

import pytest
import torch
from cayley_unitary_adapters_llm.lib.backbone import (
    Teacher,
    adapters_disabled,
    insert_adapters,
    trainable_parameters,
)
from cayley_unitary_adapters_llm.lib.training import (
    compute_losses,
    distillation_loss,
    heldout_cross_entropy,
    linear_warmup_decay,
    train_adapters,
)
from common import tiny_llama
from torch.utils.data import DataLoader, TensorDataset

EOS = 3


def _training_cfg(**overrides):
    training = {
        "epochs": 1,
        "micro_batch_size": 2,
        "grad_accumulation_steps": 2,
        "lr": 5e-2,
        "warmup_steps": 1,
        "adam_betas": [0.9, 0.999],
        "adam_eps": 1e-8,
        "weight_decay": 0.0,
        "max_grad_norm": None,
        "kd_weight": 0.1,
        "ce_weight": 2.0,
        "kd_temperature": 1.5,
        "eval_every_steps": 2,
        "loss_chunk_positions": None,
        "gradient_checkpointing": False,
    }
    training.update(overrides)
    return {"training": training}


def _frozen_tiny_model():
    model = tiny_llama(vocab_size=64, hidden=32, layers=2)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def test_distillation_loss_is_zero_for_identical_logits_and_masks_eos():
    logits = torch.randn(2, 5, 11)
    targets = torch.randint(0, 11, (2, 5))
    assert distillation_loss(
        logits, logits.clone(), targets, EOS, 1.5
    ) == pytest.approx(0.0, abs=1e-6)
    other = torch.randn(2, 5, 11)
    all_eos = torch.full((2, 5), EOS)
    assert float(distillation_loss(logits, other, all_eos, EOS, 1.5)) == 0.0
    assert float(distillation_loss(logits, other, targets, EOS, 1.5)) > 0.0


def test_linear_warmup_decay_schedule():
    values = [linear_warmup_decay(step, 2, 10) for step in range(10)]
    assert values[0] == pytest.approx(0.5)
    assert values[1] == pytest.approx(1.0)
    assert values[2] == pytest.approx(1.0)
    assert values[-1] == pytest.approx(0.125)


def test_self_teacher_bypasses_adapters():
    model = _frozen_tiny_model()
    input_ids = torch.randint(0, 64, (1, 6))
    with torch.no_grad():
        original = model(input_ids=input_ids).logits
    insert_adapters(
        model,
        {
            "type": "cayley_bdu",
            "block_size": 4,
            "readout": "sign",
            "init_skew_std": 0.0,
            "fixed_seed": 0,
            "sites": ["all_projections"],
        },
        torch.float32,
    )
    for parameter in trainable_parameters(model):
        with torch.no_grad():
            parameter.normal_(0, 1.0)
    teacher = Teacher("self_without_adapters", None, model)
    assert torch.allclose(teacher.logits(input_ids), original, atol=1e-5)
    with torch.no_grad():
        assert not torch.allclose(
            model(input_ids=input_ids).logits, original, atol=1e-3
        )
    with adapters_disabled(model):
        with torch.no_grad():
            assert torch.allclose(
                model(input_ids=input_ids).logits, original, atol=1e-5
            )


def test_train_adapters_updates_only_adapters_and_logs_history():
    model = _frozen_tiny_model()
    frozen_before = {n: p.clone() for n, p in model.named_parameters()}
    insert_adapters(
        model,
        {
            "type": "cayley_bdu",
            "block_size": 4,
            "readout": "sign",
            "init_skew_std": 0.0,
            "fixed_seed": 0,
            "sites": ["model.layers.1.mlp.up_proj", "model.layers.0.self_attn.v_proj"],
        },
        torch.float32,
    )
    parameters = trainable_parameters(model)
    assert sum(p.numel() for p in parameters) == 2 * 8 * 6
    torch.manual_seed(0)
    data = torch.randint(0, 64, (16, 12))
    train_loader = DataLoader(TensorDataset(data[4:]), batch_size=2)
    validation_loader = DataLoader(TensorDataset(data[:4]), batch_size=2)
    teacher = Teacher("self_without_adapters", None, model)
    result = train_adapters(
        model,
        parameters,
        teacher,
        train_loader,
        validation_loader,
        _training_cfg(),
        torch.device("cpu"),
        EOS,
    )
    assert result.optimizer_steps == 3
    assert len(result.history) == 3
    assert {"loss", "ce", "kd", "lr", "grad_norm"} <= set(result.history[0])
    assert [v["step"] for v in result.validation] == [2, 3]
    assert result.tokens_seen == 12 * 12
    assert any(torch.count_nonzero(p) > 0 for p in parameters)
    for name, parameter in model.named_parameters():
        if name in frozen_before:
            assert torch.equal(parameter, frozen_before[name])


def test_warmup_longer_than_training_fails_clearly():
    model = _frozen_tiny_model()
    insert_adapters(
        model,
        {"type": "diagonal_scale", "sites": ["model.layers.0.mlp.up_proj"]},
        torch.float32,
    )
    loader = DataLoader(TensorDataset(torch.randint(0, 64, (8, 6))), batch_size=2)
    with pytest.raises(ValueError, match="warmup_steps"):
        train_adapters(
            model,
            trainable_parameters(model),
            Teacher("none", None, model),
            loader,
            loader,
            _training_cfg(warmup_steps=50, kd_weight=0.0),
            torch.device("cpu"),
            EOS,
        )


def _adapted_model_with_random_adapters():
    model = _frozen_tiny_model()
    insert_adapters(
        model,
        {
            "type": "cayley_bdu",
            "block_size": 4,
            "readout": "sign",
            "init_skew_std": 0.0,
            "fixed_seed": 0,
            "sites": ["model.layers.1.self_attn.v_proj"],
        },
        torch.float32,
    )
    torch.manual_seed(1)
    for parameter in trainable_parameters(model):
        with torch.no_grad():
            parameter.normal_(0, 0.5)
    return model


def _losses_and_gradients(model, input_ids, training_cfg):
    for parameter in trainable_parameters(model):
        parameter.grad = None
    teacher = Teacher("self_without_adapters", None, model)
    total, parts = compute_losses(model, teacher, input_ids, EOS, training_cfg)
    total.backward()
    return parts, [p.grad.clone() for p in trainable_parameters(model)]


@pytest.mark.parametrize("gradient_checkpointing", [False, True])
def test_chunked_losses_match_single_pass_losses_and_gradients(gradient_checkpointing):
    model = _adapted_model_with_random_adapters()
    model.train()
    torch.manual_seed(2)
    input_ids = torch.randint(0, 64, (2, 13))
    input_ids[0, 5] = EOS
    reference_parts, reference_grads = _losses_and_gradients(
        model, input_ids, _training_cfg()["training"]
    )
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        model.config.use_cache = False
    chunked_parts, chunked_grads = _losses_and_gradients(
        model, input_ids, _training_cfg(loss_chunk_positions=5)["training"]
    )
    for key in ("ce", "kd", "loss"):
        assert chunked_parts[key] == pytest.approx(
            reference_parts[key], rel=1e-5, abs=1e-7
        )
    for chunked, reference in zip(chunked_grads, reference_grads, strict=True):
        assert torch.allclose(chunked, reference, rtol=1e-4, atol=1e-7)


def test_chunked_heldout_cross_entropy_matches_single_pass():
    model = _adapted_model_with_random_adapters()
    loader = DataLoader(TensorDataset(torch.randint(0, 64, (4, 11))), batch_size=2)
    single_pass = heldout_cross_entropy(model, loader, torch.device("cpu"))
    chunked = heldout_cross_entropy(model, loader, torch.device("cpu"), 4)
    assert chunked == pytest.approx(single_pass, rel=1e-6)


def test_training_with_chunked_loss_and_checkpointing_runs():
    model = _adapted_model_with_random_adapters()
    data = torch.randint(0, 64, (8, 10))
    loader = DataLoader(TensorDataset(data), batch_size=2)
    result = train_adapters(
        model,
        trainable_parameters(model),
        Teacher("self_without_adapters", None, model),
        loader,
        loader,
        _training_cfg(loss_chunk_positions=4, gradient_checkpointing=True),
        torch.device("cpu"),
        EOS,
    )
    assert result.optimizer_steps == 2
    assert model.model.gradient_checkpointing
