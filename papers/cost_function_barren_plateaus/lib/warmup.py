"""Warm-up example of the paper (Results, "Warm-up example"; Fig. 2; Prop. 1).

Ansatz ``V(theta) = (x)_j exp(-i theta^j sigma_x^(j) / 2)`` on ``|0...0>``.
The output is a product state, so each qubit is simulated as its own 2-vector
``RX(theta^j)|0>``; this is an exact simulation of the circuit, not an
evaluation of the closed forms being tested. All functions are vectorised
over a leading batch axis of parameter samples.
"""

from __future__ import annotations

import numpy as np


def single_qubit_zero_probability(theta: np.ndarray) -> np.ndarray:
    """``|<0| RX(theta) |0>|^2`` by applying the 2x2 RX matrix to ``|0>``."""
    amplitude_zero = np.cos(theta / 2.0)  # first column of RX(theta)
    amplitude_one = -1j * np.sin(theta / 2.0)
    norm = np.abs(amplitude_zero) ** 2 + np.abs(amplitude_one) ** 2
    return np.abs(amplitude_zero) ** 2 / norm


def global_fidelity(thetas: np.ndarray) -> np.ndarray:
    """``|<0|V|0>|^2`` for batches shaped ``(batch, n)``.

    Gradients of ``C_G`` are computed as ``-d(fidelity)`` because ``1 - F``
    rounds to 1 in float64 once ``F < 1e-16``, which happens for n >~ 30.
    """
    return np.prod(single_qubit_zero_probability(thetas), axis=-1)


def global_cost(thetas: np.ndarray) -> np.ndarray:
    """``C_G = 1 - |<0|V|0>|^2`` for parameter batches shaped ``(batch, n)``."""
    return 1.0 - global_fidelity(thetas)


def local_cost(thetas: np.ndarray) -> np.ndarray:
    """``C_L = 1 - (1/n) sum_j P(q_j = 0)`` for batches shaped ``(batch, n)``."""
    return 1.0 - np.mean(single_qubit_zero_probability(thetas), axis=-1)


def parameter_shift_gradient(
    cost_function, thetas: np.ndarray, index: int
) -> np.ndarray:
    """Exact derivative w.r.t. ``theta^index`` by the two-term shift rule.

    For a gate ``exp(-i theta sigma / 2)``,
    ``dC/dtheta = [C(theta + pi/2) - C(theta - pi/2)] / 2`` exactly.
    """
    shift = np.zeros(thetas.shape[-1])
    shift[index] = np.pi / 2.0
    return 0.5 * (cost_function(thetas + shift) - cost_function(thetas - shift))


def sample_uniform_angles(
    n_samples: int, n_qubits: int, rng: np.random.Generator
) -> np.ndarray:
    """Angles ``theta^j ~ U[-pi, pi]`` i.i.d. (as in Prop. 1), shape ``(samples, n)``."""
    return rng.uniform(-np.pi, np.pi, size=(n_samples, n_qubits))


def landscape_slice(n_qubits: int, theta_1: np.ndarray, theta_2: np.ndarray):
    """Fig. 2 cross-section: the first half of the angles equal ``theta_1``, the rest ``theta_2``.

    With this slice ``C_G = 1 - cos^n(theta_1/2) cos^n(theta_2/2)`` narrows
    with n while ``C_L`` is n-independent, which is what Fig. 2 shows
    (a declared choice: the paper does not state how angles map to the slice).

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        ``(C_G, C_L)`` with the broadcast shape of ``theta_1`` and ``theta_2``.
    """
    half = n_qubits // 2
    theta_1, theta_2 = np.broadcast_arrays(theta_1, theta_2)
    angles = np.empty(theta_1.shape + (n_qubits,))
    angles[..., :half] = theta_1[..., None]
    angles[..., half:] = theta_2[..., None]
    return global_cost(angles), local_cost(angles)
