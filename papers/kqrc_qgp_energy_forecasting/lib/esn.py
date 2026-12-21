"""Echo State Network reservoirs for the ESN-KRR baseline (Sec. IV) and its joint variant.

The paper's ESN-KRR "trains a separate reservoir for each customer" with the same
kernel-ridge readout as KQRC-RM; no ESN hyperparameters are given. Here:

* leaky tanh ESN, h_t = (1 - a) h_{t-1} + a tanh(W_in u_t + W h_{t-1} + b), h_0 = 0;
* W sparse (density 0.1) Gaussian, rescaled to the configured spectral radius;
  W_in and b uniform in [-input_scale, input_scale];
* hyperparameters (size, spectral radius, leak) chosen by the same training-window LOO
  criterion as every other readout (Fair Baseline Plan).
"""

from __future__ import annotations

import numpy as np


def esn_states(
    inputs: np.ndarray,
    size: int,
    spectral_radius: float,
    leak: float,
    input_scale: float,
    rng: np.random.Generator,
    density: float = 0.1,
) -> np.ndarray:
    """Run one ESN over the scaled inputs.

    Parameters
    ----------
    inputs : numpy.ndarray
        Shape ``(T, d)``: one customer (d = 1) or several (joint ESN).
    size : int
        Reservoir size.
    spectral_radius, leak, input_scale : float
        Usual ESN hyperparameters.
    rng : numpy.random.Generator
        Seeded generator for the random weights.

    Returns
    -------
    numpy.ndarray
        Reservoir states, shape ``(T, size)``.
    """
    T, d = inputs.shape
    W = rng.normal(size=(size, size)) * (rng.random((size, size)) < density)
    radius = np.max(np.abs(np.linalg.eigvals(W)))
    W = W * (spectral_radius / radius) if radius > 0 else W
    W_in = rng.uniform(-input_scale, input_scale, size=(size, d))
    bias = rng.uniform(-input_scale, input_scale, size=size)
    h = np.zeros(size)
    states = np.empty((T, size))
    for t in range(T):
        h = (1 - leak) * h + leak * np.tanh(W_in @ inputs[t] + W @ h + bias)
        states[t] = h
    return states


def persistence(series: np.ndarray, origin: int, horizons: int) -> np.ndarray:
    """Naive forecast: the last observed value for every horizon."""
    return np.full(horizons, series[origin])


def lag_features(series: np.ndarray) -> np.ndarray:
    """Raw scaled values as per-hour features (the windowing is done by the readout)."""
    return series.reshape(series.shape[0], -1)
