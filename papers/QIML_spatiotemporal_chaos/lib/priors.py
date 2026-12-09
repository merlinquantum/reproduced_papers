"""Prior distributions over field-value bins (the Q-Prior and its classical controls).

Every prior is a probability vector over the same ``n_bins`` equal-width bins of
the **field value** ``u``, spanning the training-split range. This is the target
the released generator scripts fit (LOG.md D1). Arms (Fair Baseline Plan):

==========  ===========================================  ==================
kind        meaning                                      trainable params
==========  ===========================================  ==================
none        A0, no prior term (λ forced to 0)            0
qcbm        A1, Q-Prior from the exact-statevector QCBM  3 · n_qubits · L
empirical   A2, the training histogram itself            0
gmm         A3, Gaussian mixture on the bin axis         3 · K
uniform     A5, uniform over bins                        0
photonic    A1P, MerLin boson-sampling Born machine      phases of the mesh
            (Phase 4 adaptation, ``lib/prior_merlin.py``)
==========  ===========================================  ==================

``fit_mode`` reproduces the released procedure (``per_unit_average``: one
generator per training trajectory, outputs averaged, as in
``postprocessing/modelload_down_ks.py``) or fits once to the pooled training
histogram (``global``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import merlin as ml
import numpy as np
import torch

from .prior_merlin import fit_photonic_prior_to_histogram
from .qcbm import fit_qcbm_to_histogram

logger = logging.getLogger(__name__)

PRIOR_KINDS = ("none", "qcbm", "empirical", "gmm", "uniform", "photonic")


@dataclass
class ValueBinning:
    """Equal-width bins of the field value fixed on the training split.

    Attributes
    ----------
    edges : numpy.ndarray
        ``n_bins + 1`` bin edges.
    """

    edges: np.ndarray

    @property
    def n_bins(self) -> int:
        return self.edges.size - 1

    @property
    def centers(self) -> np.ndarray:
        return 0.5 * (self.edges[:-1] + self.edges[1:])

    def histogram(self, values: np.ndarray) -> np.ndarray:
        """Normalised histogram; values outside the range are clipped into the end bins."""
        clipped = np.clip(values.ravel(), self.edges[0], self.edges[-1])
        counts, _ = np.histogram(clipped, bins=self.edges)
        return counts / counts.sum()


@dataclass
class Prior:
    """A fitted prior over value bins.

    Attributes
    ----------
    kind : str
        One of :data:`PRIOR_KINDS`.
    probs : numpy.ndarray or None
        Probability vector over bins (None for ``kind="none"``).
    trainable_params : int
        Parameters of the generative model producing ``probs``.
    stored_numbers : int
        Numbers that must be stored to reproduce ``probs`` (C5 accounting).
    fit : dict
        Fit diagnostics (loss histories, unit counts).
    """

    kind: str
    probs: np.ndarray | None
    trainable_params: int
    stored_numbers: int
    fit: dict[str, Any] = field(default_factory=dict)


def make_value_binning(train_trajectories: np.ndarray, n_bins: int) -> ValueBinning:
    """Bins spanning the min–max of the training split (released code: global min–max)."""
    low, high = float(train_trajectories.min()), float(train_trajectories.max())
    return ValueBinning(edges=np.linspace(low, high, n_bins + 1))


def _sample_values(
    values: np.ndarray, n_samples: int | None, rng: np.random.Generator
) -> np.ndarray:
    """Released generators fit a histogram of 5,000 values sampled without replacement."""
    flat = values.ravel()
    if n_samples is None or n_samples >= flat.size:
        return flat
    return rng.choice(flat, size=n_samples, replace=False)


def _gmm_probs(
    params: torch.Tensor, centers: torch.Tensor, n_components: int
) -> torch.Tensor:
    logits, means, log_scales = params.view(3, n_components)
    weights = torch.softmax(logits, dim=0)
    scales = torch.exp(log_scales)
    density = (
        torch.exp(-0.5 * ((centers[:, None] - means[None, :]) / scales[None, :]) ** 2)
        / scales[None, :]
    )
    mixture = density @ weights
    return mixture / mixture.sum()


def fit_gmm_to_histogram(
    target: torch.Tensor,
    centers: np.ndarray,
    n_components: int,
    epochs: int,
    lr: float,
    seed: int,
    log_every: int,
    label: str,
) -> tuple[torch.Tensor, list[float]]:
    """Fit a K-component Gaussian mixture on the bin axis with the QCBM's loss and budget.

    Means start at evenly spaced quantiles of the target, scales at the bin
    range / K, plus a seeded jitter, so different seeds give different fits.

    Returns
    -------
    tuple
        Final probabilities and loss history.
    """
    target = target.to(torch.float64)
    centers_t = torch.as_tensor(centers, dtype=torch.float64)
    cdf = torch.cumsum(target, 0)
    quantiles = (torch.arange(n_components, dtype=torch.float64) + 0.5) / n_components
    init_means = centers_t[
        torch.searchsorted(cdf, quantiles).clamp(max=centers_t.numel() - 1)
    ]
    span = float(centers_t[-1] - centers_t[0])
    generator = torch.Generator().manual_seed(seed)
    jitter = (
        0.01
        * span
        * torch.randn(n_components, generator=generator, dtype=torch.float64)
    )
    params = torch.cat(
        (
            torch.zeros(n_components, dtype=torch.float64),
            init_means + jitter,
            torch.full(
                (n_components,), np.log(span / n_components), dtype=torch.float64
            ),
        )
    ).requires_grad_(True)
    optimizer = torch.optim.Adam([params], lr=lr, betas=(0.9, 0.99))
    history: list[float] = []
    for step in range(1, epochs + 1):
        optimizer.zero_grad()
        loss = torch.sum((_gmm_probs(params, centers_t, n_components) - target) ** 2)
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
        if step % log_every == 0 or step == epochs:
            logger.info(
                "PRIOR_FIT_ITERATION | unit=%s | step=%d/%d | loss_l2sq=%.6e",
                label,
                step,
                epochs,
                history[-1],
            )
    return _gmm_probs(params.detach(), centers_t, n_components), history


def build_prior(
    prior_cfg: dict, train_trajectories: np.ndarray, binning: ValueBinning, seed: int
) -> Prior:
    """Fit the configured prior on training trajectories only.

    Parameters
    ----------
    prior_cfg : dict
        The ``prior`` config section (``kind``, ``fit_mode``, ``fit_epochs``,
        ``fit_lr``, ``samples_per_unit``, ``max_units``, ``log_every`` and
        kind-specific keys ``n_qubits``/``n_layers``, ``n_components``, or
        ``n_modes``/``n_photons``/``computation_space`` for ``photonic``).
    train_trajectories : numpy.ndarray
        ``(n_traj, n_time, n_space)`` training split.
    binning : ValueBinning
        Value bins (``2**n_qubits`` bins for every arm, so all arms share bins).
    seed : int
        Seed for sampling and generator initialisation.

    Returns
    -------
    Prior
    """
    kind = prior_cfg["kind"]
    if kind not in PRIOR_KINDS:
        raise ValueError(f"prior.kind must be one of {PRIOR_KINDS}, got {kind!r}")
    n_bins = binning.n_bins
    if kind == "none":
        return Prior(kind, None, 0, 0)
    if kind == "uniform":
        return Prior(kind, np.full(n_bins, 1.0 / n_bins), 0, 0)
    if kind == "empirical":
        probs = binning.histogram(train_trajectories)
        return Prior(kind, probs, 0, n_bins, {"source": "pooled training histogram"})

    rng = np.random.default_rng(seed)
    fit_mode = prior_cfg["fit_mode"]
    if fit_mode == "global":
        units = [train_trajectories]
    elif fit_mode == "per_unit_average":
        n_units = min(int(prior_cfg["max_units"]), train_trajectories.shape[0])
        units = [train_trajectories[i] for i in range(n_units)]
    else:
        raise ValueError(
            f"prior.fit_mode must be 'global' or 'per_unit_average', got {fit_mode!r}"
        )

    unit_probs, histories = [], []
    hardware: dict[str, Any] = {}
    for unit_index, unit in enumerate(units):
        target = torch.as_tensor(
            binning.histogram(_sample_values(unit, prior_cfg["samples_per_unit"], rng))
        )
        label = "global" if fit_mode == "global" else f"traj={unit_index}"
        unit_seed = seed * 100_003 + unit_index
        if kind == "qcbm":
            model, history = fit_qcbm_to_histogram(
                target,
                int(prior_cfg["n_qubits"]),
                int(prior_cfg["n_layers"]),
                int(prior_cfg["fit_epochs"]),
                float(prior_cfg["fit_lr"]),
                unit_seed,
                int(prior_cfg["log_every"]),
                label,
            )
            with torch.no_grad():
                unit_probs.append(model().numpy())
            trainable = model.n_params
        elif kind == "photonic":
            model, history = fit_photonic_prior_to_histogram(
                target,
                int(prior_cfg["n_modes"]),
                int(prior_cfg["n_photons"]),
                prior_cfg["computation_space"],
                int(prior_cfg["fit_epochs"]),
                float(prior_cfg["fit_lr"]),
                unit_seed,
                int(prior_cfg["log_every"]),
                label,
            )
            with torch.no_grad():
                unit_probs.append(model().numpy())
            trainable = model.n_params
            hardware = {
                "computation_space": str(model.layer.computation_space.value),
                "detector_model": "threshold",
                "n_photons": int(prior_cfg["n_photons"]),
                "n_modes": int(prior_cfg["n_modes"]),
                "input_state": model.input_state,
                "n_outcomes": int(model.layer.output_size),
                "measurement_strategy": "MeasurementStrategy.probs(computation_space=UNBUNCHED)",
                "pooling": "contiguous: outcome k -> bin floor(k * n_bins / n_outcomes)",
                "simulator": f"MerLin {ml.__version__} exact (shots=0)",
            }
        else:
            n_components = int(prior_cfg["n_components"])
            probs, history = fit_gmm_to_histogram(
                target,
                binning.centers,
                n_components,
                int(prior_cfg["fit_epochs"]),
                float(prior_cfg["fit_lr"]),
                unit_seed,
                int(prior_cfg["log_every"]),
                label,
            )
            unit_probs.append(probs.numpy())
            trainable = 3 * n_components
        histories.append(history[-1])
        logger.info(
            "PRIOR_UNIT_FITTED | kind=%s | unit=%s | final_loss_l2sq=%.6e",
            kind,
            label,
            history[-1],
        )

    probs = np.mean(unit_probs, axis=0)
    probs = probs / probs.sum()
    return Prior(
        kind,
        probs,
        trainable,
        trainable * len(units),
        {
            "fit_mode": fit_mode,
            "n_units": len(units),
            "final_unit_losses": histories,
            **({"photonic": hardware} if hardware else {}),
        },
    )


def prior_fit_quality(
    probs: np.ndarray | None, reference: np.ndarray
) -> dict[str, float] | None:
    """Squared-L2 and Jensen–Shannon distance between a prior and a reference histogram."""
    if probs is None:
        return None
    return {
        "l2sq": float(np.sum((probs - reference) ** 2)),
        "js_divergence": jensen_shannon(probs, reference),
    }


def jensen_shannon(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    """Jensen–Shannon divergence in nats between two probability vectors."""
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)

    def _kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log(a[mask] / (b[mask] + eps))))

    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)
