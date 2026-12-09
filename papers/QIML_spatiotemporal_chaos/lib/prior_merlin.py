"""Photonic Born machine prior (MerLin adaptation of the Q-Prior, LOG.md Phase 4).

This is a **photonic adaptation**, not part of the original method. It replaces
the qubit QCBM (``lib/qcbm.py``) with an input-free boson-sampling Born machine
and keeps everything else of the Q-Prior protocol: same target histogram, same
squared-L2 loss, same Adam settings, same value bins.

Circuit: ``n_photons`` indistinguishable photons in ``n_modes`` modes, spread
evenly over the modes (e.g. 13 modes, 5 photons → ``[1,0,0,1,0,0,1,0,0,1,0,0,1]``),
one trainable ``CircuitBuilder.add_entangling_layer()`` mesh, and exact
detection probabilities on the UNBUNCHED space (threshold detectors,
collision-free patterns, ``C(n_modes, n_photons)`` outcomes).

Outcome → bin pooling: MerLin orders the ``C(n_modes, n_photons)`` patterns in
its ``output_keys`` order. Outcome ``k`` is summed into value bin
``floor(k · n_bins / n_outcomes)``, a fixed contiguous map. This order is as
arbitrary as the QCBM's bitstring-index order; it is not learned.
"""

from __future__ import annotations

import logging

import merlin as ml
import torch

logger = logging.getLogger(__name__)

_REAL = torch.float64
COMPUTATION_SPACES = {"unbunched": ml.ComputationSpace.UNBUNCHED}


def spread_input_state(n_modes: int, n_photons: int) -> list[int]:
    """Place photons as evenly as possible over the modes, first and last mode included.

    Parameters
    ----------
    n_modes : int
        Number of optical modes.
    n_photons : int
        Number of photons, at least 2 (a single photon is a trivial linear-optical baseline).

    Returns
    -------
    list[int]
        Occupation list of length ``n_modes`` with ``n_photons`` ones.
    """
    if n_photons < 2:
        raise ValueError(
            f"The photonic prior needs at least 2 photons, got {n_photons}"
        )
    if n_photons > n_modes:
        raise ValueError(f"n_photons={n_photons} exceeds n_modes={n_modes}")
    state = [0] * n_modes
    for photon in range(n_photons):
        state[round(photon * (n_modes - 1) / (n_photons - 1))] = 1
    return state


def contiguous_pooling_matrix(n_outcomes: int, n_bins: int) -> torch.Tensor:
    """Fixed 0/1 matrix summing outcome ``k`` into bin ``floor(k · n_bins / n_outcomes)``.

    Every bin receives at least one outcome when ``n_outcomes >= n_bins``.
    """
    if n_outcomes < n_bins:
        raise ValueError(
            f"{n_outcomes} photonic outcomes cannot cover {n_bins} bins; add modes or photons"
        )
    pooling = torch.zeros(n_outcomes, n_bins, dtype=_REAL)
    outcome_index = torch.arange(n_outcomes)
    pooling[outcome_index, (outcome_index * n_bins) // n_outcomes] = 1.0
    return pooling


class PhotonicBornMachine(torch.nn.Module):
    """Input-free MerLin interferometer whose pooled detection distribution is the prior.

    Parameters
    ----------
    n_modes : int
        Number of optical modes.
    n_photons : int
        Number of photons (>= 2).
    n_bins : int
        Number of value bins of the output distribution.
    computation_space : str
        Key of :data:`COMPUTATION_SPACES`; only ``"unbunched"`` (threshold detection).
    seed : int
        Seed for MerLin's phase initialisation. The global torch RNG is restored
        afterwards so the forecaster initialisation does not depend on the prior arm.
    """

    def __init__(
        self,
        n_modes: int,
        n_photons: int,
        n_bins: int,
        computation_space: str,
        seed: int,
    ):
        super().__init__()
        if computation_space not in COMPUTATION_SPACES:
            raise ValueError(
                f"prior.computation_space must be one of {sorted(COMPUTATION_SPACES)}, "
                f"got {computation_space!r}"
            )
        self.input_state = spread_input_state(n_modes, n_photons)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            builder = ml.CircuitBuilder(n_modes=n_modes)
            builder.add_entangling_layer()
            self.layer = ml.QuantumLayer(
                builder=builder,
                input_state=self.input_state,
                n_photons=n_photons,
                measurement_strategy=ml.MeasurementStrategy.probs(
                    computation_space=COMPUTATION_SPACES[computation_space]
                ),
                dtype=_REAL,
            )
        self.register_buffer(
            "pooling", contiguous_pooling_matrix(self.layer.output_size, n_bins)
        )

    def outcome_probabilities(self) -> torch.Tensor:
        """Exact probabilities over the ``C(n_modes, n_photons)`` detection patterns."""
        return self.layer().reshape(-1).to(_REAL)

    def forward(self) -> torch.Tensor:
        return self.outcome_probabilities() @ self.pooling

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.layer.parameters() if p.requires_grad)


def fit_photonic_prior_to_histogram(
    target: torch.Tensor,
    n_modes: int,
    n_photons: int,
    computation_space: str,
    epochs: int,
    lr: float,
    seed: int,
    log_every: int,
    label: str,
) -> tuple[PhotonicBornMachine, list[float]]:
    """Fit the photonic Born machine with the QCBM's squared-L2 loss and Adam settings.

    Parameters
    ----------
    target : torch.Tensor
        Normalised histogram over value bins.
    n_modes, n_photons : int
        Interferometer size.
    computation_space : str
        Detection space key (``"unbunched"``).
    epochs : int
        Adam steps, one exact-probability evaluation per step.
    lr : float
        Adam learning rate (betas (0.9, 0.99), as for the QCBM).
    seed : int
        Seed for the phase initialisation.
    log_every : int
        Log ``PRIOR_FIT_ITERATION`` at INFO every this many steps.
    label : str
        Identifier for log lines.

    Returns
    -------
    tuple
        Trained model and the loss history.
    """
    target = target.to(_REAL)
    model = PhotonicBornMachine(
        n_modes, n_photons, target.numel(), computation_space, seed
    )
    logger.info(
        "PHOTONIC_PRIOR_BUILT | modes=%d | photons=%d | input_state=%s | "
        "computation_space=%s | outcomes=%d | bins=%d | params=%d",
        n_modes,
        n_photons,
        model.input_state,
        model.layer.computation_space,
        model.layer.output_size,
        target.numel(),
        model.n_params,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.99))
    history: list[float] = []
    for step in range(1, epochs + 1):
        optimizer.zero_grad()
        loss = torch.sum((model() - target) ** 2)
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
    return model, history
