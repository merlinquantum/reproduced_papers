"""Rectangular mesh of tunable basic units (TBUs), as in Fig. 1a and Eqs. 12-13.

Conventions (reference code ``apply_depth_layer_batch`` at commit 4d425bf):

- Layer ``r`` (0-based) of an even-``m`` mesh couples modes ``(0,1), (2,3), ...``
  when ``r`` is even (``m/2`` TBUs) and ``(1,2), (3,4), ...`` when ``r`` is odd
  (``m/2 - 1`` TBUs); the special case ``m = 2`` uses ``(0,1)`` in every layer.
- Layer ``r`` of an odd-``m`` mesh couples ``(0,1), ..., (m-3,m-2)`` when ``r``
  is even and ``(1,2), ..., (m-2,m-1)`` when ``r`` is odd (``(m-1)/2`` TBUs).
- TBUs are numbered layer by layer, by increasing mode inside a layer. TBU ``k``
  takes ``theta = pi/2 * s[2k]`` and ``phi = 2 pi * s[2k+1]``, where ``s`` in
  [0, 1] is the embedding network's output.
- Eq. 12: ``T(theta, phi) = [[e^{i phi} cos theta, -sin theta],
  [e^{i phi} sin theta, cos theta]]`` acts on the two coupled rows of ``U``
  (``U <- T_layer U``).

Only the columns of ``U`` for the occupied input modes are needed by the kernel
(``(U_i^dagger U_j)[S, S] = U_i[:, S]^dagger U_j[:, S]``), so the mesh propagates
an ``(m, n_cols)`` block instead of the full ``m x m`` unitary.
"""

from __future__ import annotations

import math

import torch


def layer_couplings(n_modes: int, depth: int) -> list[list[int]]:
    """Return, for each layer, the upper mode index of every TBU in that layer."""
    if n_modes < 2:
        raise ValueError(f"n_modes must be >= 2, got {n_modes}")
    if depth < 1:
        raise ValueError(f"depth must be >= 1, got {depth}")
    layers = []
    for layer in range(depth):
        if n_modes % 2 == 0:
            if layer % 2 == 0 or n_modes == 2:
                tops = list(range(0, n_modes - 1, 2))
            else:
                tops = list(range(1, n_modes - 2, 2))
        else:
            offset = 0 if layer % 2 == 0 else 1
            tops = [offset + 2 * i for i in range(n_modes // 2)]
        layers.append(tops)
    return layers


def n_tbu(n_modes: int, depth: int) -> int:
    """Number of TBUs (Eq. 13; equals the reference ``pad_input`` count / 2)."""
    return sum(len(tops) for tops in layer_couplings(n_modes, depth))


def n_circuit_parameters(n_modes: int, depth: int) -> int:
    """Number of phase parameters ``d = 2 N_TBU`` fed by the embedding network."""
    return 2 * n_tbu(n_modes, depth)


def angles_from_embedding(embedding: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Map network outputs in [0, 1] to TBU phases (theta in [0, pi/2], phi in [0, 2pi]).

    Parameters
    ----------
    embedding : torch.Tensor
        Shape ``(..., 2 * N_TBU)``.

    Returns
    -------
    tuple of torch.Tensor
        ``theta`` and ``phi``, each of shape ``(..., N_TBU)``.
    """
    pairs = embedding.reshape(*embedding.shape[:-1], -1, 2)
    return pairs[..., 0] * (math.pi / 2), pairs[..., 1] * (2 * math.pi)


def propagate_columns(
    theta: torch.Tensor,
    phi: torch.Tensor,
    n_modes: int,
    depth: int,
    columns: torch.Tensor,
    *,
    tbu_amplitude: float = 1.0,
) -> torch.Tensor:
    """Apply the mesh to a block of input columns.

    Parameters
    ----------
    theta, phi : torch.Tensor
        TBU angles of shape ``(..., N_TBU)`` (real).
    n_modes, depth : int
        Mesh size ``m`` and number of layers ``l``.
    columns : torch.Tensor
        Complex input block of shape ``(m, k)`` (for example the identity
        columns of the occupied input modes).
    tbu_amplitude : float
        Field transmissivity ``Gamma = sqrt(1 - kappa_TBU)`` applied to every
        TBU (Eqs. 19-20). Default value is 1.0 (lossless).

    Returns
    -------
    torch.Tensor
        ``U(theta, phi) @ columns`` with shape ``(..., m, k)``.
    """
    complex_dtype = columns.dtype
    expected = n_tbu(n_modes, depth)
    if theta.shape[-1] != expected or phi.shape[-1] != expected:
        raise ValueError(
            f"Expected {expected} TBU angles for m={n_modes}, l={depth}; "
            f"got {theta.shape[-1]} and {phi.shape[-1]}"
        )
    batch_shape = theta.shape[:-1]
    cos_t = torch.cos(theta).to(complex_dtype)
    sin_t = torch.sin(theta).to(complex_dtype)
    phase = torch.polar(torch.ones_like(phi), phi).to(complex_dtype)
    if tbu_amplitude != 1.0:
        cos_t = cos_t * tbu_amplitude
        sin_t = sin_t * tbu_amplitude

    state = columns.expand(*batch_shape, *columns.shape).clone()
    index = 0
    for tops in layer_couplings(n_modes, depth):
        count = len(tops)
        top_rows = torch.tensor(tops, device=columns.device)
        bottom_rows = top_rows + 1
        c = cos_t[..., index : index + count, None]
        s = sin_t[..., index : index + count, None]
        e = phase[..., index : index + count, None]
        upper = state[..., top_rows, :]
        lower = state[..., bottom_rows, :]
        new_upper = e * c * upper - s * lower
        new_lower = e * s * upper + c * lower
        state = state.index_copy(-2, top_rows, new_upper).index_copy(
            -2, bottom_rows, new_lower
        )
        index += count
    return state


def occupied_columns(
    n_modes: int, n_photons: int, *, dtype: torch.dtype, device: torch.device | str
) -> torch.Tensor:
    """Identity columns of the first ``n_photons`` modes (input ``|1^n 0^{m-n}>``)."""
    if not 1 <= n_photons <= n_modes:
        raise ValueError(
            f"Need 1 <= n_photons <= n_modes, got n={n_photons}, m={n_modes}"
        )
    return torch.eye(n_modes, dtype=dtype, device=device)[:, :n_photons].contiguous()


def full_unitary(
    theta: torch.Tensor, phi: torch.Tensor, n_modes: int, depth: int
) -> torch.Tensor:
    """Full ``m x m`` mesh unitary (used in tests and cross-checks)."""
    complex_dtype = (
        torch.complex128 if theta.dtype == torch.float64 else torch.complex64
    )
    identity = torch.eye(n_modes, dtype=complex_dtype, device=theta.device)
    return propagate_columns(theta, phi, n_modes, depth, identity)


__all__ = [
    "angles_from_embedding",
    "full_unitary",
    "layer_couplings",
    "n_circuit_parameters",
    "n_tbu",
    "occupied_columns",
    "propagate_columns",
]
