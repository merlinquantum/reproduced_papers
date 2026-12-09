"""Prior-regularisation terms that couple a prior over value bins to the predictor.

Two formulations are implemented (Fair Baseline Plan, LOG.md D5/D6):

``code`` (V-code) — the released ``script/train_q_KS.py`` term, reproduced
line by line:
    roll the model out ``rollout_steps`` times from the batch inputs; at each
    step form ``softmax(|û| / T)`` over the **flattened batch × space
    positions**, average it in ``target_bins`` contiguous chunks, average over
    steps; coarsen the prior (a histogram over **value** bins) to
    ``target_bins`` by contiguous group means; then
    ``KL = F.kl_div(q.log(), p, reduction="batchmean")`` (that is
    ``Σ p log(p/q) / target_bins``) and an unsquared ``‖q − p‖₂`` called "MMD".
    The two vectors index different things (positions vs value bins). With
    ``detach=True`` the magnitudes are detached as in the released KF/TCF
    scripts (``clone().detach().requires_grad_(True)``), so no gradient reaches
    the predictor.

``fixed`` (V-fixed) — the paper's description:
    ``q̂`` is a differentiable (Gaussian-kernel) soft histogram of the
    predicted **values** over the same coarsened value bins as the prior;
    ``KL = D_KL(q̂ ‖ p)`` and ``MMD² = (q̂ − p)ᵀ G (q̂ − p)`` with a Gaussian
    kernel ``G`` on the bin centres.

Both use the same rollout so that compute per step is identical.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

_EPS = 1e-8


def coarsen(probs: torch.Tensor, target_bins: int) -> torch.Tensor:
    """Contiguous group-mean coarsening used by the released code, renormalised."""
    group = probs.numel() // target_bins
    if group < 1:
        raise ValueError(
            f"Cannot coarsen {probs.numel()} entries to {target_bins} bins"
        )
    coarse = probs[: target_bins * group].view(target_bins, group).mean(dim=1)
    return coarse / coarse.sum()


def rollout(
    model: torch.nn.Module, inputs: torch.Tensor, steps: int
) -> list[torch.Tensor]:
    """Differentiable autoregressive rollout; returns ``steps`` predicted states."""
    states, current = [], inputs
    for _ in range(steps):
        current = model(current)[0]
        states.append(current)
    return states


def _code_position_distribution(
    state: torch.Tensor, temperature: float, target_bins: int, detach: bool
) -> torch.Tensor:
    magnitude = state.abs()
    if detach:
        # Released KF/TCF behaviour: cuts the graph between model and prior terms.
        magnitude = magnitude.clone().detach().requires_grad_(True)
    distribution = torch.softmax(magnitude.flatten() / temperature, dim=0)
    group = distribution.numel() // target_bins
    distribution = (
        distribution[: target_bins * group].view(target_bins, group).mean(dim=1)
    )
    return (distribution + _EPS) / (distribution.sum() + target_bins * _EPS)


def soft_value_histogram(
    values: torch.Tensor, centers: torch.Tensor, bandwidth: float
) -> torch.Tensor:
    """Gaussian-kernel soft histogram of ``values`` over ``centers`` (differentiable)."""
    logits = -0.5 * ((values.reshape(-1, 1) - centers.reshape(1, -1)) / bandwidth) ** 2
    return torch.softmax(logits, dim=1).mean(dim=0)


def prior_terms(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    prior_probs: torch.Tensor,
    value_centers: torch.Tensor,
    loss_cfg: dict,
) -> dict[str, torch.Tensor]:
    """Compute the KL, "MMD" and peak prior terms for one batch.

    Parameters
    ----------
    model : torch.nn.Module
        Predictor returning ``(prediction, reconstruction)``.
    inputs : torch.Tensor
        Batch of states ``(batch, n_space)``.
    prior_probs : torch.Tensor
        Prior over the fine value bins (length ``n_bins``).
    value_centers : torch.Tensor
        Fine value-bin centres (length ``n_bins``).
    loss_cfg : dict
        ``loss`` section: ``prior_variant`` (``code``/``fixed``),
        ``rollout_steps``, ``target_bins``, ``temperature``, ``detach_prior_input``,
        ``soft_hist_bandwidth_bins``, ``soft_hist_max_values`` (int or None:
        number of predicted values sampled for the V-fixed soft histogram;
        None uses all), ``mmd_bandwidth_bins``, ``peak_threshold``.

    Returns
    -------
    dict
        Scalar tensors ``kl``, ``mmd`` and ``peak``.
    """
    target_bins = int(loss_cfg["target_bins"])
    prior_coarse = coarsen(prior_probs, target_bins)
    states = rollout(model, inputs, int(loss_cfg["rollout_steps"]))
    variant = loss_cfg["prior_variant"]

    if variant == "code":
        per_step = [
            _code_position_distribution(
                s,
                float(loss_cfg["temperature"]),
                target_bins,
                bool(loss_cfg["detach_prior_input"]),
            )
            for s in states
        ]
        predicted = torch.stack(per_step).mean(dim=0)
        predicted = predicted / predicted.sum()
        kl = F.kl_div(predicted.log(), prior_coarse, reduction="batchmean")
        mmd = torch.norm(predicted - prior_coarse, p=2)
    elif variant == "fixed":
        group = value_centers.numel() // target_bins
        centers = (
            value_centers[: target_bins * group].view(target_bins, group).mean(dim=1)
        )
        bin_width = float(centers[1] - centers[0])
        values = torch.stack(states).reshape(-1)
        max_values = loss_cfg["soft_hist_max_values"]
        if max_values is not None and values.numel() > int(max_values):
            # Unbiased mini-batch estimate of the soft histogram: the full
            # (values x bins) kernel matrix costs ~6x a V-code step on MPS.
            # Indices come from the global torch RNG, so runs stay seeded.
            index = torch.randint(
                values.numel(), (int(max_values),), device=values.device
            )
            values = values[index]
        if bool(loss_cfg["detach_prior_input"]):
            values = values.detach()
        predicted = soft_value_histogram(
            values, centers, float(loss_cfg["soft_hist_bandwidth_bins"]) * bin_width
        )
        predicted = (predicted + _EPS) / (predicted.sum() + target_bins * _EPS)
        prior_safe = (prior_coarse + _EPS) / (prior_coarse.sum() + target_bins * _EPS)
        kl = torch.sum(predicted * (predicted.log() - prior_safe.log()))
        gram = torch.exp(
            -0.5
            * (
                (centers[:, None] - centers[None, :])
                / (float(loss_cfg["mmd_bandwidth_bins"]) * bin_width)
            )
            ** 2
        )
        diff = predicted - prior_coarse
        mmd = diff @ gram @ diff
    else:
        raise ValueError(
            f"loss.prior_variant must be 'code' or 'fixed', got {variant!r}"
        )

    peak_mask = prior_coarse > float(loss_cfg["peak_threshold"])
    peak = (
        F.mse_loss(predicted[peak_mask], prior_coarse[peak_mask])
        if bool(peak_mask.any())
        else predicted.sum() * 0.0
    )
    return {"kl": kl, "mmd": mmd, "peak": peak}
