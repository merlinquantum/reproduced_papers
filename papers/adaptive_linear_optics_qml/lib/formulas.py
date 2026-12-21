"""The paper's closed-form expressions (Sec. 4), implemented as written.

Each function names the equation it implements. The input state is always
t = (1^n, 0^(m-n)). Adaptive outcomes p, q live on the first k modes and
final outcomes s on the remaining m - k modes (Fig. 1).
"""

from __future__ import annotations

from itertools import combinations
from math import comb, sqrt

import numpy as np

from .adaptive import AdaptiveInterferometer
from .fock import fock_basis, occupation_factorial
from .permanents import permanent, repeated_submatrix


def probability_k0(
    unitary: np.ndarray, num_photons: int, outcome: tuple[int, ...]
) -> float:
    """Eq. 26: Pr_{m,n}[s] = |Per U_{s,t}|^2 / s! for Boson Sampling (k = 0)."""
    num_modes = unitary.shape[0]
    if sum(outcome) != num_photons:
        return 0.0
    input_state = (1,) * num_photons + (0,) * (num_modes - num_photons)
    amplitude = permanent(repeated_submatrix(unitary, outcome, input_state))
    return abs(amplitude) ** 2 / occupation_factorial(outcome)


def branch_amplitude(
    device: AdaptiveInterferometer,
    adaptive_outcome: tuple[int, ...],
    final_outcome: tuple[int, ...],
) -> complex:
    """Eq. 33 coefficient: Per(U^p_{(p,s),t}) / sqrt(p! s!)."""
    unitary = device.unitary_for_outcome(adaptive_outcome)
    joint = (*adaptive_outcome, *final_outcome)
    if sum(joint) != device.num_photons:
        return 0.0 + 0.0j
    value = permanent(repeated_submatrix(unitary, joint, device.input_state))
    return value / sqrt(
        occupation_factorial(adaptive_outcome) * occupation_factorial(final_outcome)
    )


def joint_probability(
    device: AdaptiveInterferometer,
    adaptive_outcome: tuple[int, ...],
    final_outcome: tuple[int, ...],
) -> float:
    """Eq. 27: Pr_total[p, s] = |Per U^p_{(p,s),t}|^2 / (p! s!)."""
    return abs(branch_amplitude(device, adaptive_outcome, final_outcome)) ** 2


def final_probability(
    device: AdaptiveInterferometer, final_outcome: tuple[int, ...]
) -> tuple[float, int]:
    """Eq. 28: Pr_final[s] = (1/s!) sum_{p in Phi_{k,r}} |Per U^p_{(p,s),t}|^2 / p!.

    Returns
    -------
    tuple of (float, int)
        The probability and the number of terms in the sum, |Phi_{k,r}|
        with r = n - |s|.
    """
    detected_adaptive = device.num_photons - sum(final_outcome)
    if detected_adaptive < 0:
        return 0.0, 0
    adaptive_outcomes = fock_basis(device.num_adaptive, detected_adaptive)
    total = sum(joint_probability(device, p, final_outcome) for p in adaptive_outcomes)
    return float(total), len(adaptive_outcomes)


def overlap_amplitude_k0(
    unitary_u: np.ndarray, unitary_v: np.ndarray, num_photons: int
) -> complex:
    """Eq. 31: <phi|psi> = Per[(U^dagger V)_n], the top-left n x n block."""
    product = unitary_u.conj().T @ unitary_v
    return permanent(product[:num_photons, :num_photons])


def _check_pair(
    device_u: AdaptiveInterferometer, device_v: AdaptiveInterferometer
) -> None:
    same_shape = (
        device_u.num_modes == device_v.num_modes
        and device_u.num_photons == device_v.num_photons
        and device_u.num_adaptive == device_v.num_adaptive
    )
    if not same_shape:
        raise ValueError("Both adaptive interferometers need the same (m, n, k)")


def inner_product_eq34(
    device_u: AdaptiveInterferometer,
    device_v: AdaptiveInterferometer,
    outcome_p: tuple[int, ...],
    outcome_q: tuple[int, ...],
) -> tuple[complex, int]:
    """Eq. 34: <psi_p|psi_q> as a sum over s in Phi_{m-k, n-r}.

    <psi_p|psi_q> = (p! q!)^(-1/2) sum_s (1/s!) Per(U^{p dagger}_{t,(p,s)}) Per(V^q_{(q,s),t})

    Returns
    -------
    tuple of (complex, int)
        The (unnormalised) inner product and the number of terms |Phi_{m-k,n-r}|.
    """
    _check_pair(device_u, device_v)
    detected = sum(outcome_p)
    if sum(outcome_q) != detected:
        return 0.0 + 0.0j, 0
    num_modes, num_adaptive = device_u.num_modes, device_u.num_adaptive
    input_state = device_u.input_state
    u_dagger = device_u.unitary_for_outcome(outcome_p).conj().T
    v_matrix = device_v.unitary_for_outcome(outcome_q)
    final_outcomes = fock_basis(
        num_modes - num_adaptive, device_u.num_photons - detected
    )
    total = 0.0 + 0.0j
    for final_outcome in final_outcomes:
        left = permanent(
            repeated_submatrix(u_dagger, input_state, (*outcome_p, *final_outcome))
        )
        right = permanent(
            repeated_submatrix(v_matrix, (*outcome_q, *final_outcome), input_state)
        )
        total += left * right / occupation_factorial(final_outcome)
    normalisation = sqrt(
        occupation_factorial(outcome_p) * occupation_factorial(outcome_q)
    )
    return total / normalisation, len(final_outcomes)


def inner_product_lemma1(
    device_u: AdaptiveInterferometer,
    device_v: AdaptiveInterferometer,
    outcome_p: tuple[int, ...],
    outcome_q: tuple[int, ...],
) -> tuple[complex, int]:
    """Lemma 1 (Eq. 35): <psi_p|psi_q> as a sum over C(n, r)^2 triple products.

    For i, j in {0,1}^n with |i| = |j| = r:

    - A_i = U^{p dagger}_{(i, 0^{m-n}), (p, 0^{m-k})}  (r x r, Eq. 36);
    - B_j = V^q_{(q, 0^{m-k}), (j, 0^{m-n})}  (r x r, Eq. 37);
    - C_{i,j} = U^{p dagger}_{(1^n - i, 0^{m-n}), (0^k, 1^{m-k})}
      V^q_{(0^k, 1^{m-k}), (1^n - j, 0^{m-n})}  ((n-r) x (n-r), Eq. 38).

    The rows of U^{p dagger} and the columns of V^q are input modes (the first
    n). The columns of U^{p dagger} and the rows of V^q are output modes.

    Returns
    -------
    tuple of (complex, int)
        The (unnormalised) inner product and the number of (i, j) terms.
    """
    _check_pair(device_u, device_v)
    detected = sum(outcome_p)
    if sum(outcome_q) != detected:
        return 0.0 + 0.0j, 0
    num_modes = device_u.num_modes
    num_photons = device_u.num_photons
    num_adaptive = device_u.num_adaptive
    u_dagger = device_u.unitary_for_outcome(outcome_p).conj().T
    v_matrix = device_v.unitary_for_outcome(outcome_q)

    adaptive_columns_p = np.repeat(np.arange(num_adaptive), outcome_p)
    adaptive_rows_q = np.repeat(np.arange(num_adaptive), outcome_q)
    unmeasured_modes = np.arange(num_adaptive, num_modes)
    input_modes = range(num_photons)

    subsets = [
        np.array(chosen, dtype=int) for chosen in combinations(input_modes, detected)
    ]
    complements = [
        np.array([mode for mode in input_modes if mode not in set(chosen)], dtype=int)
        for chosen in subsets
    ]
    # Precompute the per-subset factors; only C couples i and j.
    per_a = [permanent(u_dagger[np.ix_(rows, adaptive_columns_p)]) for rows in subsets]
    per_b = [permanent(v_matrix[np.ix_(adaptive_rows_q, cols)]) for cols in subsets]
    left_blocks = [u_dagger[np.ix_(rows, unmeasured_modes)] for rows in complements]
    right_blocks = [v_matrix[np.ix_(unmeasured_modes, cols)] for cols in complements]

    total = 0.0 + 0.0j
    for index_i, left in enumerate(left_blocks):
        for index_j, right in enumerate(right_blocks):
            total += per_a[index_i] * per_b[index_j] * permanent(left @ right)
    normalisation = sqrt(
        occupation_factorial(outcome_p) * occupation_factorial(outcome_q)
    )
    return total / normalisation, len(subsets) ** 2


def normalised_overlap(
    inner_pq: complex, squared_norm_p: float, squared_norm_q: float
) -> float:
    """Eq. 39: |<psi_p|psi_q>|^2 / (<psi_p|psi_p> <psi_q|psi_q>)."""
    if squared_norm_p <= 0.0 or squared_norm_q <= 0.0:
        raise ValueError("Normalised overlap needs outcomes with nonzero probability")
    return abs(inner_pq) ** 2 / (squared_norm_p * squared_norm_q)


def probability_term_count(num_adaptive: int, detected_adaptive: int) -> int:
    """|Phi_{k,r}| = C(k+r-1, r): number of terms in Eq. 28 (Table 2)."""
    if num_adaptive == 0:
        return 1 if detected_adaptive == 0 else 0
    return comb(num_adaptive + detected_adaptive - 1, detected_adaptive)


def eq34_term_count(
    num_modes: int, num_photons: int, num_adaptive: int, detected: int
) -> int:
    """|Phi_{m-k, n-r}| = C(m-k+n-r-1, n-r): number of terms in Eq. 34."""
    remaining_photons = num_photons - detected
    remaining_modes = num_modes - num_adaptive
    return comb(remaining_modes + remaining_photons - 1, remaining_photons)


def lemma1_term_count(num_photons: int, detected: int) -> int:
    """C(n, r)^2: number of (i, j) terms in Lemma 1 (Tables 3-4)."""
    return comb(num_photons, detected) ** 2
