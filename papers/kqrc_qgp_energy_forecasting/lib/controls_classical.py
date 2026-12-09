"""Classical controls for the C1 fair comparison (Phase 5; LOG.md "Phase 5 Comparison Plan").

Not part of the paper. Two controls for KQRC-RM:

* ``StochasticBinaryReservoir`` (SBR): a generic, randomly wired, input-driven stochastic binary
  reservoir. KQRC-RM is provably a Markov chain over measured bits (LOG.md structural finding 1).
  SBR keeps that structure (n binary units per customer, Bernoulli updates conditioned on the
  previous bits and the input, chain coupling between streams, shot-averaged unit marginals) but
  replaces the circuit-derived transition law with random classical weights. If SBR matches
  KQRC-RM, the quantum-circuit origin of the transitions is not what drives the accuracy.
* ``moving_average_forecast``: a constant forecast equal to the mean of the last L training hours,
  with L selected on the training window. It tests the "smoothed level forecaster" mechanism
  found in the Phase 3 diagnostics (a post-hoc mechanism control).
"""

from __future__ import annotations

import numpy as np
import torch


class StochasticBinaryReservoir:
    """Shot-based stochastic binary reservoir with sigmoid-Bernoulli units.

    b_i(t) ~ Bernoulli(sigmoid(gain * (sum_j W_ij b_j(t-1) + u_i x_t + c_i))), and with chain
    coupling unit 0 of stream s also receives ``w_c * b_{n-1}^{(s-1)}(t-1)``. The weights are
    shared by all streams, as KQRC-RM uses one circuit for every customer.

    Parameters
    ----------
    n_streams, n_units : int
        Customers and binary units per customer.
    gain : float
        Pre-activation gain g (the reservoir hyperparameter selected by LOO).
    coupling : str
        ``"chain"`` or ``"none"``.
    shots : int
        Independent trajectories.
    weight_rng : numpy.random.Generator
        Draws W (N(0, 1/n), half the entries dropped), u (N(0, 4)), c (centred) and w_c (N(0, 1)).
    generator : torch.Generator
        Bernoulli sampling generator on ``device``.
    device : str
        Torch device.
    """

    def __init__(
        self,
        n_streams: int,
        n_units: int,
        gain: float,
        coupling: str,
        shots: int,
        weight_rng: np.random.Generator,
        generator: torch.Generator,
        device: str,
    ):
        if coupling not in ("chain", "none"):
            raise ValueError("coupling must be 'chain' or 'none'")
        n = n_units
        W = weight_rng.normal(0.0, 1.0 / np.sqrt(n), (n, n)) * (
            weight_rng.random((n, n)) < 0.5
        )
        u = weight_rng.normal(0.0, 2.0, n)
        c = weight_rng.normal(-W.sum(1) / 2.0, 0.5)
        w_c = weight_rng.normal(0.0, 1.0)
        as_t = {"dtype": torch.float64, "device": device}
        self.W, self.u, self.c = (torch.as_tensor(a, **as_t) for a in (W, u, c))
        self.w_c = float(w_c)
        self.n_streams, self.n_units, self.gain = n_streams, n, gain
        self.coupling, self.shots = coupling, shots
        self.generator, self.device = generator, device

    def run(self, inputs) -> np.ndarray:
        """Shot-averaged P(b_i = 1) per step, shape (T, S, n), for scaled inputs (T, S)."""
        x = torch.as_tensor(np.asarray(inputs), dtype=torch.float64, device=self.device)
        T, S = x.shape
        bits = torch.zeros(
            (self.shots, S, self.n_units), dtype=torch.float64, device=self.device
        )
        out = np.empty((T, S, self.n_units))
        for t in range(T):
            pre = bits @ self.W.T + self.u * x[t][None, :, None] + self.c
            if self.coupling == "chain" and S > 1:
                pre[:, 1:, 0] += self.w_c * bits[:, :-1, -1]
            probs = torch.sigmoid(self.gain * pre)
            bits = torch.bernoulli(probs, generator=self.generator)
            out[t] = bits.mean(0).cpu().numpy()
        return out


def moving_average_forecast(
    series: np.ndarray,
    window_start: int,
    origin: int,
    horizons: int,
    lengths: list[int],
) -> dict:
    """Constant forecast = mean of the last L hours, with L selected on the training window only.

    For each L, the selection error is the mean over h = 1..H of the mean absolute error of
    ``mean(x[t-L+1 .. t])`` against ``x[t+h]`` over the training origins t with
    ``window_start + L - 1 <= t <= origin - h``. Ties go to the smaller L (L = 1 is persistence).

    Raises
    ------
    ValueError
        If no L leaves at least one training origin for every horizon.
    """
    best = None
    for length in sorted(lengths):
        per_h = []
        for h in range(1, horizons + 1):
            origins = range(window_start + length - 1, origin - h + 1)
            errs = [
                abs(series[t - length + 1 : t + 1].mean() - series[t + h])
                for t in origins
            ]
            if not errs:
                break
            per_h.append(np.mean(errs))
        if len(per_h) < horizons:
            continue
        score = float(np.mean(per_h))
        if best is None or score < best[0]:
            best = (score, length)
    if best is None:
        raise ValueError("no window length leaves a training origin for every horizon")
    score, length = best
    level = float(series[origin - length + 1 : origin + 1].mean())
    return {
        "predictions": np.full(horizons, level),
        "selected": {"window_length": length},
        "selection_mae": score,
    }
