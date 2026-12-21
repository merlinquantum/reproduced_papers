"""Closed forms and bounds stated in the paper, transcribed equation by equation.

All formulas use the paper's normalisation: a parameter ``theta`` enters
through ``exp(-i theta sigma / 2)`` and ``Tr[sigma_nu^2] = 2^m`` for a Pauli
acting on an m-qubit block (Methods, Eq. 13).
"""

from __future__ import annotations

from .ansatz import BLOCK_SIZE, BlockTarget, backward_light_cone, forward_light_cone


def warmup_global_gradient_variance(n_qubits: int) -> float:
    """Warm-up example: ``Var[dC_G / dtheta^j] = (1/8)(3/8)^(n-1)`` (Results)."""
    return 0.125 * (3.0 / 8.0) ** (n_qubits - 1)


def warmup_local_gradient_variance(n_qubits: int) -> float:
    """Warm-up example: ``Var[dC_L / dtheta^j] = 1 / (8 n^2)`` (Results)."""
    return 1.0 / (8.0 * n_qubits**2)


def narrow_gorge_global_upper_bound(n_qubits: int, delta: float) -> float:
    """Proposition 1: ``Pr{C_G <= delta} <= (1 - delta)^-1 2^-n`` for delta in (0, 1)."""
    if not 0.0 < delta < 1.0:
        raise ValueError(f"Proposition 1 (global) needs delta in (0, 1), got {delta}")
    return 2.0 ** (-n_qubits) / (1.0 - delta)


def narrow_gorge_local_lower_bound(n_qubits: int, delta: float) -> float:
    """Proposition 1: ``Pr{C_L <= delta} >= (2 delta - 1)^2 / (1/(2n) + (2 delta - 1)^2)``.

    Valid for delta in [1/2, 1].
    """
    if not 0.5 <= delta <= 1.0:
        raise ValueError(f"Proposition 1 (local) needs delta in [1/2, 1], got {delta}")
    gap = (2.0 * delta - 1.0) ** 2
    return gap / (1.0 / (2.0 * n_qubits) + gap)


def single_layer_local_variance(n_qubits: int, block_size: int = BLOCK_SIZE) -> float:
    """Exact ``Var[dC_L]`` for one ALA layer and input ``|0...0>`` (Supp. Note 5).

    ``Var = m 2^{3(m-1)} / (n^2 (2^{2m} - 1)^2) * D_HS(rho_h, 1/2^m)`` with
    ``D_HS(|0><0|, 1/2^m) = 1 - 2^-m``.
    """
    m = block_size
    hilbert_schmidt = 1.0 - 2.0 ** (-m)
    return (
        m
        * 2.0 ** (3 * (m - 1))
        / (n_qubits**2 * (2.0 ** (2 * m) - 1) ** 2)
        * hilbert_schmidt
    )


def theorem1_global_upper_bound(
    n_qubits: int, n_layers: int, layer: int, block_size: int = BLOCK_SIZE
) -> float:
    """Theorem 1 case (i) for ``O_G = 1 - |0><0|^{(x)n}``.

    ``F_n(L, l) = 2^{2m + (2m-1)(L-l)} c_1^2 R / ((2^{2m} - 1) 3^{n/m} 2^{(2 - 3/m) n})``
    with ``c_1 = -1`` and one rank-1 projector per subsystem, so ``R = 1``.
    """
    m = block_size
    numerator = 2.0 ** (2 * m + (2 * m - 1) * (n_layers - layer))
    denominator = (
        (2.0 ** (2 * m) - 1) * 3.0 ** (n_qubits / m) * 2.0 ** ((2 - 3 / m) * n_qubits)
    )
    return numerator / denominator


def hilbert_schmidt_epsilon_zero_state(n_subsystem_qubits: int) -> float:
    """``epsilon(rho) = D_HS(rho, 1/d)`` for ``rho = |0...0><0...0|`` on ``n`` qubits."""
    return 1.0 - 2.0 ** (-n_subsystem_qubits)


def local_term_epsilon(block_size: int = BLOCK_SIZE) -> float:
    """``epsilon(O_i)`` for ``O_i = |0><0|_j (x) 1`` on an m-qubit subsystem.

    ``Tr[O^2] - Tr[O]^2 / 2^m = 2^{m-1} - 2^{2m-2} / 2^m = 2^{m-2}``.
    """
    return 2.0 ** (block_size - 2)


def theorem2_local_lower_bound(
    n_qubits: int, n_layers: int, target: BlockTarget, block_size: int = BLOCK_SIZE
) -> float:
    """Theorem 2 lower bound ``G_n(L, l)`` for ``O_L = 1 - (1/n) sum_j |0><0|_j``.

    ``G_n = 2^{m(l+1)-1} / ((2^{2m}-1)^2 (2^m+1)^{L+l})
    * sum_{i in i_LC} sum_{(k,k') in k_LCB, k' >= k} c_i^2 eps(rho_{k,k'}) eps(O_i)``

    - ``i_LC``: local terms whose qubit lies in the forward light cone of W;
      ``c_i = -1/n``.
    - ``k_LCB``: aligned subsystems ``S_k = (2k, 2k+1)`` contained in the
      backward light cone of W; ``rho_{k,k'}`` is ``|0><0|`` on
      ``S_k ... S_k'``.

    Returns ``0.0`` when no subsystem lies in the backward light cone (e.g. W
    in an offset first layer); the bound is then trivial.
    """
    m = block_size
    forward = forward_light_cone(n_qubits, n_layers, target)
    backward = backward_light_cone(n_qubits, n_layers, target)
    subsystems_in_cone = sorted(
        k
        for k in range(n_qubits // m)
        if {m * k + offset for offset in range(m)} <= backward
    )
    epsilon_rho_sum = 0.0
    for first_index, k in enumerate(subsystems_in_cone):
        for k_prime in subsystems_in_cone[first_index:]:
            epsilon_rho_sum += hilbert_schmidt_epsilon_zero_state(m * (k_prime - k + 1))
    term_sum = (
        len(forward) * (1.0 / n_qubits) ** 2 * local_term_epsilon(m) * epsilon_rho_sum
    )
    layer = target.layer
    prefactor = 2.0 ** (m * (layer + 1) - 1) / (
        (2.0 ** (2 * m) - 1) ** 2 * (2.0**m + 1) ** (n_layers + layer)
    )
    return prefactor * term_sum
