"""Linear-optics primitives: MZI meshes, Fock bases and permanent amplitudes.

Conventions follow the authors' code (`function/Clements.py`, `function/BS.py` in
light156/MultiphoQML @ 555e9e5):

* Modes are 0-indexed here; the authors' mode lists are 1-indexed and are converted
  by the callers.
* An MZI on modes (a, b) with internal phase ``theta`` and external phase ``phi`` is

  .. code-block:: text

      T = i e^{i theta/2} [[e^{i phi} sin(theta/2),  cos(theta/2)],
                           [e^{i phi} cos(theta/2), -sin(theta/2)]]

  and a mesh applies the MZIs left to right, ``U = T_K ... T_2 T_1``.
* For an input Fock configuration ``s`` and output configuration ``t`` the amplitude
  is ``perm(U[t, s]) / sqrt(prod(s!) prod(t!))`` where ``U[t, s]`` repeats row ``i``
  ``t_i`` times and column ``j`` ``s_j`` times.
"""

from __future__ import annotations

import itertools
import math
from functools import cache

import numpy as np
import torch

COMPLEX_DTYPE = torch.complex128
REAL_DTYPE = torch.float64


def mzi_mesh_unitary(
    n_modes: int,
    mode_pairs: list[tuple[int, int]],
    theta: torch.Tensor,
    phi: torch.Tensor,
) -> torch.Tensor:
    """Build the unitary of a sequence of MZIs, batched over leading dimensions.

    Parameters
    ----------
    n_modes : int
        Number of optical modes ``m``.
    mode_pairs : list of tuple of int
        0-indexed mode pairs ``(a, b)``, one per MZI, in the order light meets them.
    theta : torch.Tensor
        Internal phases, shape ``(..., K)`` with ``K = len(mode_pairs)``.
    phi : torch.Tensor
        External phases, same shape as ``theta``.

    Returns
    -------
    torch.Tensor
        Complex unitary of shape ``(..., m, m)``.

    Raises
    ------
    ValueError
        If the phase tensors do not have one entry per MZI.
    """
    if theta.shape != phi.shape or theta.shape[-1] != len(mode_pairs):
        raise ValueError(
            f"theta {tuple(theta.shape)} and phi {tuple(phi.shape)} must both end in "
            f"K={len(mode_pairs)}"
        )
    batch_shape = theta.shape[:-1]
    unitary = torch.eye(n_modes, dtype=COMPLEX_DTYPE, device=theta.device).expand(
        *batch_shape, n_modes, n_modes
    )
    theta = theta.to(REAL_DTYPE)
    phi = phi.to(REAL_DTYPE)
    for k, (mode_a, mode_b) in enumerate(mode_pairs):
        half = theta[..., k] / 2
        prefactor = 1j * torch.exp(1j * half)
        phase = torch.exp(1j * phi[..., k])
        t_aa = (phase * torch.sin(half) * prefactor)[..., None]
        t_ab = (torch.cos(half) * prefactor)[..., None]
        t_ba = (phase * torch.cos(half) * prefactor)[..., None]
        t_bb = (-torch.sin(half) * prefactor)[..., None]
        row_a = unitary[..., mode_a, :]
        row_b = unitary[..., mode_b, :]
        rows = list(unitary.unbind(-2))
        rows[mode_a] = t_aa * row_a + t_ab * row_b
        rows[mode_b] = t_ba * row_a + t_bb * row_b
        unitary = torch.stack(rows, dim=-2)
    return unitary


def clements_mode_pairs(n_modes: int) -> list[tuple[int, int]]:
    """Return the rectangular (Clements) mesh used by the authors, 0-indexed.

    Column ``k`` even couples (0,1), (2,3), ...; column ``k`` odd couples (1,2),
    (3,4), ...; there are ``n_modes`` columns, i.e. ``m(m-1)/2`` MZIs.
    """
    pairs: list[tuple[int, int]] = []
    for column in range(n_modes):
        start = 0 if column % 2 == 0 else 1
        pairs.extend((i, i + 1) for i in range(start, n_modes - 1, 2))
    return pairs


def one_indexed_pairs(
    pairs: list[list[int]] | list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Convert the authors' 1-indexed mode pairs to 0-indexed tuples."""
    return [(int(a) - 1, int(b) - 1) for a, b in pairs]


def haar_unitary(n_modes: int, generator: np.random.Generator) -> np.ndarray:
    """Draw a Haar-random unitary (QR with phase fix, Mezzadri 2006).

    Parameters
    ----------
    n_modes : int
        Matrix dimension.
    generator : numpy.random.Generator
        Source of randomness, so every draw is reproducible from a seed.

    Returns
    -------
    numpy.ndarray
        Complex ``(n_modes, n_modes)`` unitary.
    """
    z = (
        generator.standard_normal((n_modes, n_modes))
        + 1j * generator.standard_normal((n_modes, n_modes))
    ) / np.sqrt(2.0)
    q, r = np.linalg.qr(z)
    diagonal = np.diagonal(r)
    return q * (diagonal / np.abs(diagonal))


@cache
def fock_basis(
    n_modes: int, n_photons: int, bunching: bool
) -> tuple[tuple[int, ...], ...]:
    """Enumerate output occupation patterns of ``n_photons`` in ``n_modes`` modes.

    Parameters
    ----------
    n_modes : int
        Number of modes.
    n_photons : int
        Total photon number.
    bunching : bool
        If False, keep only collision-free patterns (at most one photon per mode),
        as the authors' ``get_out_configs(..., if_bunching=False)``.

    Returns
    -------
    tuple of tuple of int
        Occupation vectors, in lexicographic order of the occupied-mode multisets.
        The order differs from the authors' list order; only sums and inner products
        over the basis are used, which are order independent.
    """
    if bunching:
        multisets = itertools.combinations_with_replacement(range(n_modes), n_photons)
    else:
        multisets = itertools.combinations(range(n_modes), n_photons)
    basis = []
    for occupied in multisets:
        occupation = [0] * n_modes
        for mode in occupied:
            occupation[mode] += 1
        basis.append(tuple(occupation))
    return tuple(basis)


def occupation_to_modes(occupation: tuple[int, ...] | list[int]) -> list[int]:
    """Expand an occupation vector into the list of occupied modes with repeats."""
    return [mode for mode, count in enumerate(occupation) for _ in range(int(count))]


@cache
def _ryser_subsets(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    masks = torch.tensor(
        [[(subset >> j) & 1 for j in range(n)] for subset in range(1, 1 << n)],
        dtype=REAL_DTYPE,
    )
    signs = torch.tensor(
        [(-1) ** (n - bin(subset).count("1")) for subset in range(1, 1 << n)],
        dtype=REAL_DTYPE,
    )
    return masks, signs


def permanent(matrices: torch.Tensor) -> torch.Tensor:
    """Permanent of square matrices by Ryser's formula, batched.

    Parameters
    ----------
    matrices : torch.Tensor
        Complex tensor of shape ``(..., n, n)``.

    Returns
    -------
    torch.Tensor
        Permanents, shape ``(...)``.
    """
    n = matrices.shape[-1]
    if n == 0:
        return torch.ones(matrices.shape[:-2], dtype=matrices.dtype)
    masks, signs = _ryser_subsets(n)
    masks = masks.to(device=matrices.device, dtype=matrices.dtype)
    signs = signs.to(device=matrices.device, dtype=matrices.dtype)
    # row sums over each column subset: (..., n_rows, n_subsets)
    row_sums = matrices @ masks.T
    return (row_sums.prod(dim=-2) * signs).sum(dim=-1)


def fock_amplitudes(
    unitary: torch.Tensor,
    input_occupation: list[int] | tuple[int, ...],
    output_basis: tuple[tuple[int, ...], ...],
) -> torch.Tensor:
    """Output amplitudes of a Fock input through a linear interferometer.

    Parameters
    ----------
    unitary : torch.Tensor
        Complex ``(..., m, m)`` interferometer, acting as ``a_out = U a_in``.
    input_occupation : sequence of int
        Input occupation vector of length ``m``.
    output_basis : tuple of tuple of int
        Output occupation vectors (see :func:`fock_basis`).

    Returns
    -------
    torch.Tensor
        Complex amplitudes, shape ``(..., len(output_basis))``.
    """
    input_modes = occupation_to_modes(input_occupation)
    output_modes = torch.tensor(
        [occupation_to_modes(o) for o in output_basis],
        dtype=torch.long,
        device=unitary.device,
    )
    columns = unitary[..., :, input_modes]  # (..., m, n)
    norms = torch.tensor(
        [
            math.sqrt(
                math.prod(math.factorial(c) for c in out)
                * math.prod(math.factorial(c) for c in input_occupation)
            )
            for out in output_basis
        ],
        dtype=REAL_DTYPE,
        device=unitary.device,
    )
    # Ryser materializes (..., outputs, n, 2^n - 1) row sums; chunk the outputs so
    # large Fock spaces (e.g. m = 10, n = 9: 48620 patterns) stay within memory.
    batch_elements = math.prod(unitary.shape[:-2])
    chunk = max(
        1,
        int(
            2**24
            // max(1, batch_elements * len(input_modes) * ((1 << len(input_modes)) - 1))
        ),
    )
    amplitudes = [
        permanent(columns[..., output_modes[start : start + chunk], :])
        for start in range(0, len(output_basis), chunk)
    ]
    return torch.cat(amplitudes, dim=-1) / norms.to(unitary.dtype)
