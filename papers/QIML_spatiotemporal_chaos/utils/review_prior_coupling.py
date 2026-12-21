"""What the two prior couplings transmit to the forecaster (review 2026-12-09).

No training. Float64 on CPU, model weights and examples fixed, U1 and S1 A1
(seed 0) checkpoints, one validation batch (400 states) for gradients.

* ``code``: the released term (``lib.prior_losses``, ``prior_variant="code"``).
* ``fixed``: the differentiable value-histogram approximation
  (``prior_variant="fixed"``), here with the full soft histogram, computed in
  checkpointed chunks (``soft_hist_max_values = None`` semantics).

Both are re-implemented here so that rollout states can be re-indexed; the
script first checks them against ``lib.prior_losses.prior_terms``.

Sections of the output JSON:

* ``equivalence``: re-implementation vs library on 40 states.
* ``<checkpoint>.<variant>``: loss values, unweighted gradient norms, the
  lambda-weighted prior gradient relative to the data gradient, the cosine of
  the total with the data gradient, and pairwise gradient cosines for seven
  priors on the same 1,024 training bins (left/right-shifted, broad, bimodal,
  narrow Gaussians, the A2 data histogram, uniform).
* ``permutation_U1``: row-permutation invariance of outputs, data loss, and both
  prior terms, plus the released term with the output permutation undone.
* ``vcode_expected_over_row_orders_U1``: released-term gradients averaged over
  16 matched random row orders.
* ``support_*`` / ``edge_probe``: out-of-support predictions and the soft
  histogram's gradient beyond the outermost bin.
* ``directional_probe_U1``: a plain gradient step of norm eps (1e-4, 3e-4,
  1e-3) on a training batch, and the change in the value distribution of
  10-step validation rollouts, against random directions of norm 1e-3.

Usage (from the paper folder)::

    python utils/review_prior_coupling.py [--out results/review/prior_coupling.json]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import review_common
import torch
from diagnose_e1_gap import load_model
from lib.data import build_dataloader, load_ks_splits
from lib.prior_losses import (
    _EPS,
    _code_position_distribution,
    coarsen,
    prior_terms,
    rollout,
)
from lib.priors import make_value_binning
from torch.utils.checkpoint import checkpoint

CPU = torch.device("cpu")


def build_priors(centers: np.ndarray, data_hist: np.ndarray) -> dict[str, np.ndarray]:
    def gauss(mean, sd):
        return np.exp(-0.5 * ((centers - mean) / sd) ** 2)

    def normalise(v):
        v = np.asarray(v, float)
        return v / v.sum()

    return {
        "left": normalise(gauss(-2.0, 0.7)),
        "right": normalise(gauss(2.0, 0.7)),
        "broad": normalise(gauss(0.0, 2.5)),
        "bimodal": normalise(gauss(-2.0, 0.6) + gauss(2.0, 0.6)),
        "narrow": normalise(gauss(0.0, 0.7)),
        "data_hist": normalise(data_hist),
        "uniform": normalise(np.ones_like(centers)),
    }


class Couplings:
    """Released (``code``) and soft-histogram (``fixed``) prior terms."""

    def __init__(self, loss_cfg: dict, centers_fine: torch.Tensor):
        self.cfg = loss_cfg
        self.bins = int(loss_cfg["target_bins"])
        group = centers_fine.numel() // self.bins
        self.centers = centers_fine[: self.bins * group].view(self.bins, group).mean(1)
        self.bin_width = float(self.centers[1] - self.centers[0])

    def code(self, states, prior_fine):
        prior = coarsen(prior_fine, self.bins)
        per_step = [
            _code_position_distribution(
                s, float(self.cfg["temperature"]), self.bins, False
            )
            for s in states
        ]
        q = torch.stack(per_step).mean(0)
        q = q / q.sum()
        kl = torch.nn.functional.kl_div(q.log(), prior, reduction="batchmean")
        return kl, torch.norm(q - prior, p=2)

    def soft_histogram(self, values, chunk=200_000):
        bandwidth = float(self.cfg["soft_hist_bandwidth_bins"]) * self.bin_width

        def part(v):
            logits = (
                -0.5
                * ((v.reshape(-1, 1) - self.centers.reshape(1, -1)) / bandwidth) ** 2
            )
            return torch.softmax(logits, dim=1).sum(0)

        total = 0
        for start in range(0, values.numel(), chunk):
            total = total + checkpoint(
                part, values[start : start + chunk], use_reentrant=False
            )
        return total / values.numel()

    def fixed(self, states, prior_fine):
        prior = coarsen(prior_fine, self.bins)
        q = self.soft_histogram(torch.stack(states).reshape(-1))
        q = (q + _EPS) / (q.sum() + self.bins * _EPS)
        prior_safe = (prior + _EPS) / (prior.sum() + self.bins * _EPS)
        kl = torch.sum(q * (q.log() - prior_safe.log()))
        scale = float(self.cfg["mmd_bandwidth_bins"]) * self.bin_width
        gram = torch.exp(
            -0.5 * ((self.centers[:, None] - self.centers[None, :]) / scale) ** 2
        )
        diff = q - prior
        return kl, diff @ gram @ diff


def flat_grad(output, params, retain_graph=False):
    grads = torch.autograd.grad(
        output, params, retain_graph=retain_graph, allow_unused=True
    )
    return torch.cat(
        [
            (g if g is not None else torch.zeros_like(p)).reshape(-1)
            for g, p in zip(grads, params)
        ]
    )


def cosine(a, b):
    return float(a @ b / (a.norm() * b.norm() + 1e-300))


def pairwise(vectors: dict) -> dict:
    names = list(vectors)
    return {
        f"{a}|{b}": cosine(vectors[a], vectors[b])
        for i, a in enumerate(names)
        for b in names[i + 1 :]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, default=review_common.REVIEW_OUT / "prior_coupling.json"
    )
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)

    cfg = review_common.load_run_config("U1_A0_long")
    loss_cfg = dict(cfg["loss"])
    lam = float(loss_cfg["lambda_kl"])
    if loss_cfg["lambda_mmd"] != lam or loss_cfg["lambda_peak"] != 0:
        raise ValueError("expected lambda_kl == lambda_mmd and lambda_peak == 0")
    steps = int(loss_cfg["rollout_steps"])
    splits = load_ks_splits(cfg)
    binning = make_value_binning(splits.trajectories["train"][:, :1601], 1024)
    stored_edges = np.load(review_common.run_dir("U1_A0_long") / "value_bins.npy")
    if not np.allclose(stored_edges, binning.edges):
        raise ValueError("recomputed value bins differ from the run's value_bins.npy")
    centers_fine = torch.tensor(binning.centers)
    low, high = float(binning.edges[0]), float(binning.edges[-1])
    x_val, y_val = (
        t.double() for t in next(iter(build_dataloader(cfg, "val", splits)))
    )
    x_train = next(iter(build_dataloader(cfg, "train", splits)))[0].double()

    priors = build_priors(
        binning.centers, np.load(review_common.run_dir("S1_A2_seed0") / "prior.npy")
    )
    couplings = Couplings(loss_cfg, centers_fine)
    terms = {"code": couplings.code, "fixed": couplings.fixed}

    def get_model(name):
        run_cfg = review_common.load_run_config(name)
        return (
            load_model(review_common.run_dir(name), run_cfg, 512, CPU).double().train()
        )

    centers_np = binning.centers
    report = {
        "checkpoints": {
            name: review_common.checkpoint_reference(name)
            for name in ("U1_A0_long", "S1_A1_seed0", "S1_A2_seed0")
        },
        "support": [low, high],
        "lambda": lam,
        "prior_summary": {
            name: {
                "mean": float((p * centers_np).sum()),
                "sd": float(
                    np.sqrt((p * (centers_np - (p * centers_np).sum()) ** 2).sum())
                ),
                "P(u<-1.5)": float(p[centers_np < -1.5].sum()),
                "P(u>1.5)": float(p[centers_np > 1.5].sum()),
                "aliased_sums_max_abs_dev_from_1_8": float(
                    np.abs(
                        np.array(
                            [
                                coarsen(torch.tensor(p), 128).numpy()[r::8].sum()
                                for r in range(8)
                            ]
                        )
                        - 1 / 8
                    ).max()
                ),
            }
            for name, p in priors.items()
        },
    }

    model = get_model("U1_A0_long")
    report["equivalence"] = {}
    for variant in ("code", "fixed"):
        lib_cfg = dict(loss_cfg, prior_variant=variant, soft_hist_max_values=None)
        prior = torch.tensor(priors["bimodal"])
        reference = prior_terms(model, x_val[:40], prior, centers_fine, lib_cfg)
        mine = terms[variant](rollout(model, x_val[:40], steps), prior)
        report["equivalence"][variant] = {
            "lib_kl": float(reference["kl"]),
            "review_kl": float(mine[0]),
            "lib_mmd": float(reference["mmd"]),
            "review_mmd": float(mine[1]),
        }

    for label in ("U1_A0_long", "S1_A1_seed0"):
        model = get_model(label)
        params = list(model.parameters())
        prediction, reconstruction = model(x_val)
        data_grad = flat_grad(
            torch.sum((prediction - y_val) ** 2)
            + torch.sum((reconstruction - x_val) ** 2),
            params,
        )
        block = {"data_grad_norm": float(data_grad.norm())}
        for variant, term in terms.items():
            rows, weighted = {}, {}
            for name, prior in priors.items():
                kl, mmd = term(rollout(model, x_val, steps), torch.tensor(prior))
                grad_kl = flat_grad(kl, params, retain_graph=True)
                grad_mmd = flat_grad(mmd, params)
                weighted[name] = lam * (grad_kl + grad_mmd)
                rows[name] = {
                    "KL": float(kl),
                    "MMD": float(mmd),
                    "gradKL_norm": float(grad_kl.norm()),
                    "gradMMD_norm": float(grad_mmd.norm()),
                    "weighted_prior_grad_over_data_grad": float(
                        weighted[name].norm() / data_grad.norm()
                    ),
                    "cos_prior_vs_data": cosine(weighted[name], data_grad),
                    "cos_total_vs_data": cosine(data_grad + weighted[name], data_grad),
                }
            shape = {
                n: weighted[n] - weighted["uniform"] for n in priors if n != "uniform"
            }
            block[variant] = {
                "per_prior": rows,
                "pairwise_cos": pairwise(weighted),
                "shape_component_cos": pairwise(shape),
            }
        report[label] = block
        print(label, "gradients done", flush=True)

    # Row-permutation tests at U1.
    model = get_model("U1_A0_long")
    params = list(model.parameters())
    generator = torch.Generator().manual_seed(7)
    batch = x_val.shape[0]
    permutation = torch.randperm(batch, generator=generator)
    inverse = torch.argsort(permutation)
    with torch.no_grad():
        original = rollout(model, x_val, steps)
        permuted = rollout(model, x_val[permutation], steps)
    perm = {
        "model_row_equivariance_max_abs_diff_10_steps": max(
            float((a[permutation] - b).abs().max()) for a, b in zip(original, permuted)
        )
    }

    def data_loss(x, y):
        pred, rec = model(x)
        loss = torch.sum((pred - y) ** 2) + torch.sum((rec - x) ** 2)
        return float(loss), flat_grad(loss, params)

    loss0, grad0 = data_loss(x_val, y_val)
    loss1, grad1 = data_loss(x_val[permutation], y_val[permutation])
    perm["data_loss_rel_diff"] = abs(loss1 - loss0) / abs(loss0)
    perm["data_grad_rel_diff"] = float((grad1 - grad0).norm() / grad0.norm())
    for variant, term in terms.items():
        for name in ("bimodal", "data_hist"):
            prior = torch.tensor(priors[name])
            values, grads = [], []
            for states in (
                rollout(model, x_val, steps),
                rollout(model, x_val[permutation], steps),
                [s[inverse] for s in rollout(model, x_val[permutation], steps)],
            ):
                kl, mmd = term(states, prior)
                values.append((float(kl), float(mmd)))
                grads.append(flat_grad(lam * (kl + mmd), params))
            perm[f"{variant}/{name}"] = {
                "KL_original_permuted_unpermuted": [v[0] for v in values],
                "MMD_original_permuted_unpermuted": [v[1] for v in values],
                "grad_rel_diff_permuted": float(
                    (grads[1] - grads[0]).norm() / grads[0].norm()
                ),
                "grad_cos_permuted": cosine(grads[0], grads[1]),
                "grad_rel_diff_unpermuted_outputs": float(
                    (grads[2] - grads[0]).norm() / grads[0].norm()
                ),
            }
    report["permutation_U1"] = perm

    # Released-term gradient averaged over matched random row orders.
    n_orders = 16
    orders = [torch.randperm(batch, generator=generator) for _ in range(n_orders)]
    per_order = {n: [] for n in priors}
    for order in orders:
        states = rollout(model, x_val[order], steps)
        for name, prior in priors.items():
            kl, mmd = couplings.code(states, torch.tensor(prior))
            per_order[name].append(
                flat_grad(lam * (kl + mmd), params, retain_graph=True)
            )
    mean = {n: torch.stack(v).mean(0) for n, v in per_order.items()}
    shape_mean = {n: mean[n] - mean["uniform"] for n in priors if n != "uniform"}
    shape_each = {
        n: torch.stack(
            [per_order[n][i] - per_order["uniform"][i] for i in range(n_orders)]
        )
        for n in shape_mean
    }
    chunk = batch * 512 // int(loss_cfg["target_bins"])
    report["vcode_expected_over_row_orders_U1"] = {
        "n_orders": n_orders,
        "cos_between_mean_grads": pairwise(mean),
        "mean_shape_component_cos": pairwise(shape_mean),
        "mean_shape_norm_over_rms_single_order": {
            n: float(
                shape_mean[n].norm() / shape_each[n].norm(dim=1).pow(2).mean().sqrt()
            )
            for n in shape_mean
        },
        "zero_mean_noise_reference_1_over_sqrt_n": 1 / math.sqrt(n_orders),
        "chunk_size_positions": chunk,
        "chunk_start_spatial_offsets_first_10": [(j * chunk) % 512 for j in range(10)],
    }
    print("permutation tests done", flush=True)

    # Hard histograms and out-of-support handling of the soft histogram.
    probe_values = torch.randn(1000, requires_grad=True)
    report["histc_requires_grad"] = bool(
        torch.histc(probe_values, bins=10, min=-3, max=3).requires_grad
    )
    report["bucketize_dtype"] = str(
        torch.bucketize(probe_values.detach(), torch.linspace(-3, 3, 11)).dtype
    )
    data_prior = torch.tensor(priors["data_hist"])
    for label in ("U1_A0_long", "S1_A1_seed0"):
        with torch.no_grad():
            values = torch.stack(rollout(get_model(label), x_val, steps)).reshape(-1)
        values = values.clone().requires_grad_(True)
        kl, mmd = couplings.fixed([values], data_prior)
        grad = torch.autograd.grad(kl + mmd, values)[0].abs()
        distance = (
            torch.clamp(torch.maximum(low - values, values - high), min=0)
            / couplings.bin_width
        )

        def band(mask, grad=grad):
            return {
                "n": int(mask.sum()),
                "mean_abs_grad": float(grad[mask].mean()) if mask.any() else None,
            }

        report[f"support_{label}"] = {
            "fraction_outside": float((distance > 0).double().mean()),
            "max_abs_value": float(values.abs().max()),
            "inside": band(distance == 0),
            "outside_0_to_1_bins": band((distance > 0) & (distance <= 1)),
            "outside_1_to_3_bins": band((distance > 1) & (distance <= 3)),
            "outside_gt_3_bins": band(distance > 3),
        }
    width = couplings.bin_width
    offsets = (-2.0, -0.5, 0.5, 1.0, 2.0, 4.0, 8.0)
    base = (
        torch.stack(rollout(get_model("U1_A0_long"), x_val[:20], steps))
        .reshape(-1)
        .detach()
    )
    edge_grads = []
    for offset in offsets:
        appended = torch.cat(
            [base, torch.tensor([high + offset * width])]
        ).requires_grad_(True)
        kl, mmd = couplings.fixed([appended], data_prior)
        edge_grads.append(float(torch.autograd.grad(kl + mmd, appended)[0][-1]))
    report["edge_probe"] = {
        "bin_width": width,
        "offsets_in_bins": list(offsets),
        "grad": edge_grads,
    }

    # Directional probe: small plain gradient steps from U1.
    def value_stats(m, target):
        with torch.no_grad():
            values = torch.stack(rollout(m, x_val, steps)).reshape(-1)
            kl, _ = couplings.fixed([values], torch.tensor(target))
        return {
            "mean": float(values.mean()),
            "sd": float(values.std()),
            "P(u<-1.5)": float((values < -1.5).double().mean()),
            "P(u>1.5)": float((values > 1.5).double().mean()),
            "KL_to_target": float(kl),
        }

    theta0 = torch.nn.utils.parameters_to_vector(
        get_model("U1_A0_long").parameters()
    ).detach()
    probe = {"theta_norm": float(theta0.norm()), "eps": [1e-4, 3e-4, 1e-3]}
    for variant, term in terms.items():
        for name in ("left", "right", "broad", "narrow", "bimodal", "data_hist"):
            m = get_model("U1_A0_long")
            kl, mmd = term(rollout(m, x_train, steps), torch.tensor(priors[name]))
            direction = flat_grad(kl + mmd, list(m.parameters()))
            record = {"start": value_stats(m, priors[name]), "steps": {}}
            for eps in probe["eps"]:
                torch.nn.utils.vector_to_parameters(
                    theta0 - eps * direction / direction.norm(), m.parameters()
                )
                record["steps"][str(eps)] = value_stats(m, priors[name])
            probe[f"{variant}/{name}"] = record
    controls = []
    for index in range(4):
        m = get_model("U1_A0_long")
        direction = torch.randn(
            theta0.shape, generator=torch.Generator().manual_seed(100 + index)
        )
        torch.nn.utils.vector_to_parameters(
            theta0 - 1e-3 * direction / direction.norm(), m.parameters()
        )
        controls.append(value_stats(m, priors["data_hist"]))
    probe["random_direction_eps_1e-3"] = controls
    probe["start_data_hist"] = value_stats(get_model("U1_A0_long"), priors["data_hist"])
    report["directional_probe_U1"] = probe
    review_common.write_json(report, args.out)


if __name__ == "__main__":
    main()
