"""Released prior term at initialisation and at the A1 checkpoint (review 2026-12-09).

No training beyond single Adam steps from a fixed initialisation. Float32, as in
the training runs. Sections of the output JSON:

* ``init``: fresh model (seed 0), first training batch of S1 A1 seed 0; loss and
  gradient of the released term for the saved priors (QCBM, data histogram,
  mixture, photonic, uniform, an 8-bin spike, the reversed QCBM), cosines, the
  effect of a row permutation, and one Adam step vs the no-prior step.
* ``checkpoint_A1``: the same gradient checks at the trained S1 A1 seed 0
  weights, on the first training batch.
* ``data_order``: whether the historical reachability draw shifted the first
  training batch (it did; fixed by ``training.reachability_advances_loader``).
* ``prior_builders_global_rng``: whether building each prior kind changes the
  global torch RNG (it would shift model initialisation if it did).

Usage (from the paper folder)::

    python utils/review_prior_intervention.py [--out results/review/prior_intervention.json]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import review_common
import torch
from diagnose_e1_gap import load_model
from lib.data import build_dataloader, load_ks_splits
from lib.models import KoopmanAE1D
from lib.prior_losses import prior_terms
from lib.priors import build_prior, make_value_binning
from lib.training import reachability_batch

CPU = torch.device("cpu")


def flat_grad(output, params):
    grads = torch.autograd.grad(output, params, allow_unused=True)
    return torch.cat(
        [
            (g if g is not None else torch.zeros_like(p)).reshape(-1)
            for g, p in zip(grads, params)
        ]
    )


def cosine(a, b):
    return float(a @ b / (a.norm() * b.norm()))


def gradient_block(make_model, inputs, targets, priors, centers, loss_cfg):
    permutation = torch.randperm(
        inputs.shape[0], generator=torch.Generator().manual_seed(1)
    )
    model = make_model()
    params = list(model.parameters())
    prediction, reconstruction = model(inputs)
    data_grad = flat_grad(
        torch.sum((prediction - targets) ** 2)
        + torch.sum((reconstruction - inputs) ** 2),
        params,
    )
    rows, grads, grads_permuted = {}, {}, {}
    for name, prior in priors.items():
        prior_t = torch.tensor(prior / prior.sum(), dtype=torch.float32)
        for batch, store in ((inputs, grads), (inputs[permutation], grads_permuted)):
            model = make_model()
            values = prior_terms(model, batch, prior_t, centers, loss_cfg)
            total = (
                loss_cfg["lambda_kl"] * values["kl"]
                + loss_cfg["lambda_mmd"] * values["mmd"]
            )
            store[name] = flat_grad(total, list(model.parameters()))
            if store is grads:
                rows[name] = {
                    "KL": float(values["kl"]),
                    "MMD": float(values["mmd"]),
                    "weighted_prior_grad_over_data_grad": float(
                        store[name].norm() / data_grad.norm()
                    ),
                }
    names = list(priors)
    for name in names:
        rows[name]["cos_original_vs_permuted_rows"] = cosine(
            grads[name], grads_permuted[name]
        )
        rows[name]["cos_prior_vs_data"] = cosine(grads[name], data_grad)
    return {
        "data_grad_norm": float(data_grad.norm()),
        "per_prior": rows,
        "pairwise_cos": {
            f"{a}|{b}": cosine(grads[a], grads[b])
            for i, a in enumerate(names)
            for b in names[i + 1 :]
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, default=review_common.REVIEW_OUT / "prior_intervention.json"
    )
    args = parser.parse_args()
    cfg = review_common.load_run_config("S1_A1_seed0")
    loss_cfg = dict(cfg["loss"])
    splits = load_ks_splits(cfg)
    train_values = splits.trajectories["train"][:, : cfg["dataset"]["train_window"] + 1]
    centers = torch.tensor(
        make_value_binning(train_values, 1024).centers, dtype=torch.float32
    )
    priors = {
        "qcbm": np.load(review_common.run_dir("S1_A1_seed0") / "prior.npy"),
        "data_hist": np.load(review_common.run_dir("S1_A2_seed0") / "prior.npy"),
        "gmm": np.load(review_common.run_dir("S3_A3_seed0") / "prior.npy"),
        "photonic": np.load(review_common.run_dir("A1P_seed0") / "prior.npy"),
        "uniform": np.full(1024, 1 / 1024),
        "spike": np.where((np.arange(1024) >= 500) & (np.arange(1024) < 508), 1 / 8, 0)
        + 1e-12,
    }
    priors["qcbm_reversed"] = priors["qcbm"][::-1].copy()
    inputs, targets = next(iter(build_dataloader(cfg, "train", splits)))

    def fresh_model():
        torch.manual_seed(0)
        return KoopmanAE1D(
            512,
            cfg["model"]["hidden"],
            cfg["model"]["latent"],
            torch.Generator().manual_seed(0),
            1.0,
        )

    def trained_model():
        return load_model(review_common.run_dir("S1_A1_seed0"), cfg, 512, CPU).train()

    report = {
        "checkpoints": {
            name: review_common.checkpoint_reference(name)
            for name in ("S1_A1_seed0", "S1_A2_seed0", "S3_A3_seed0", "A1P_seed0")
        },
        "init": gradient_block(fresh_model, inputs, targets, priors, centers, loss_cfg),
        "checkpoint_A1": gradient_block(
            trained_model, inputs, targets, priors, centers, loss_cfg
        ),
    }

    # One Adam step from the identical initialisation on the identical batch.
    validation_inputs = torch.tensor(
        splits.trajectories["val"][:4, :50].reshape(-1, 512)
    )

    def one_step(prior):
        model = fresh_model()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
        prediction, reconstruction = model(inputs)
        loss = torch.sum((prediction - targets) ** 2) + torch.sum(
            (reconstruction - inputs) ** 2
        )
        if prior is not None:
            values = prior_terms(
                model,
                inputs,
                torch.tensor(prior / prior.sum(), dtype=torch.float32),
                centers,
                loss_cfg,
            )
            loss = (
                loss
                + loss_cfg["lambda_kl"] * values["kl"]
                + loss_cfg["lambda_mmd"] * values["mmd"]
            )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            return model(validation_inputs)[0], torch.nn.utils.parameters_to_vector(
                model.parameters()
            )

    base_output, base_params = one_step(None)
    init_params = torch.nn.utils.parameters_to_vector(
        fresh_model().parameters()
    ).detach()
    report["one_adam_step"] = {
        "no_prior_step_norm": float((base_params - init_params).norm()),
        "per_prior": {
            name: {
                "param_change_vs_no_prior": float((params - base_params).norm()),
                "val_prediction_rms_diff": float(
                    (output - base_output).pow(2).mean().sqrt()
                ),
            }
            for name, (output, params) in ((n, one_step(p)) for n, p in priors.items())
        },
    }

    reference = next(iter(build_dataloader(cfg, "train", splits)))[0]
    historical = build_dataloader(cfg, "train", splits)
    reachability_batch(historical, advance_loader=True)
    fixed = build_dataloader(cfg, "train", splits)
    reachability_batch(fixed, advance_loader=False)
    report["data_order"] = {
        "historical_first_batch_equals_no_prior_arm": bool(
            torch.equal(reference, next(iter(historical))[0])
        ),
        "fixed_first_batch_equals_no_prior_arm": bool(
            torch.equal(reference, next(iter(fixed))[0])
        ),
    }

    logging.disable(logging.INFO)
    rng = np.random.default_rng(0)
    toy_values = rng.standard_normal((4, 50, 64)).astype(np.float32)
    builders = {}
    for kind, extra in (
        ("qcbm", {"n_qubits": 6, "n_layers": 2}),
        ("gmm", {"n_components": 8}),
        ("photonic", {"n_modes": 9, "n_photons": 4, "computation_space": "unbunched"}),
        ("empirical", {}),
        ("uniform", {}),
    ):
        prior_cfg = {
            "kind": kind,
            "fit_mode": "global",
            "fit_epochs": 3,
            "fit_lr": 0.01,
            "samples_per_unit": 500,
            "max_units": 1,
            "log_every": 10,
            **extra,
        }
        torch.manual_seed(0)
        before = torch.get_rng_state().clone()
        build_prior(prior_cfg, toy_values, make_value_binning(toy_values, 64), 0)
        builders[kind] = bool(torch.equal(before, torch.get_rng_state()))
    report["prior_builders_global_rng_unchanged"] = builders
    print(report)
    review_common.write_json(report, args.out)


if __name__ == "__main__":
    main()
