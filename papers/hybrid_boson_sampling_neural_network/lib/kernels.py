"""Boson-sampling fidelity kernels and their imperfection models.

Ideal kernel (Eq. 10, computed through Eq. 9):

    K(x_i, x_j) = |<phi| U^dagger(x_i) U(x_j) |phi>|^2 = |Per(M_ij)|^2,
    M_ij = U(x_i)[:, S]^dagger U(x_j)[:, S],

where ``S`` lists the occupied input modes (collision-free input, so ``s! t! = 1``).
Variants:

- ``boson_distinguishable``: fully distinguishable photons, ``Per(|M_ij|^2)``
  (the classical limit of Eq. 22 with ``S_jk = delta_jk``; baseline B4).
- ``boson_partial``: Eq. 22 with the uniform overlap of Eq. 23,
  ``sum_tau prod_a S_{a,tau(a)} Per(M o M*_{tau,:})`` with ``S_jk = sqrt(V_HOM)``.
- ``gaussian_embedding``: ``exp(-gamma ||x~_i - x~_j||^2)`` on the network output
  (classical trained-embedding control, baseline B3; no optics).
- ``merlin_fidelity``: the same ideal kernel evaluated by MerLin's
  ``FidelityKernel`` (Phase 4 adaptation, ``lib/kernels_merlin.py``); optional
  MerLin-native imperfections through ``merlin_noise``.

Imperfections (Fig. 8; the README lists the assumptions):

- ``shots``: each entry replaced by ``Binomial(M, K) / M`` (Eq. 18); in training
  the noisy value is used in the forward pass with a straight-through gradient,
  as in the reference ``shots_train_test.ipynb``.
- ``tbu_loss``: every TBU scaled by ``sqrt(1 - kappa)`` (Eq. 20); the kernel is the
  raw coincidence probability (no renormalisation).
- ``phase_noise``: independent ``N(0, sigma^2)`` added to every theta and phi of
  every circuit evaluation (Eq. 21); each kernel entry gets its own draw for
  ``U(x_j)`` and for ``U^dagger(x_i)``.

With no phase noise and no loss, ``K_ii = |Per(I)|^2 = 1`` exactly, and the
diagonal is set to 1 as in the reference code.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from functools import cache

import torch

from .mesh import angles_from_embedding, occupied_columns, propagate_columns

KERNEL_KINDS = (
    "boson_indistinguishable",
    "boson_distinguishable",
    "boson_partial",
    "gaussian_embedding",
    "merlin_fidelity",
)


@dataclass(frozen=True)
class KernelSpec:
    """Everything needed to evaluate one kernel entry.

    Attributes
    ----------
    kind : str
        One of ``KERNEL_KINDS``.
    n_modes, depth, n_photons : int
        Mesh size ``m``, layers ``l`` and photon number ``n``.
    complex_dtype : torch.dtype
        ``torch.complex64`` or ``torch.complex128``.
    v_hom : float
        HOM visibility for ``boson_partial``. Default value is 1.0.
    tbu_loss : float
        Per-TBU power loss ``kappa``. Default value is 0.0.
    phase_noise : float
        Phase-noise standard deviation ``sigma`` in rad. Default value is 0.0.
    shots : int or None
        Shots per kernel entry; ``None`` means exact probabilities. Default value
        is None.
    gamma : float or None
        Gaussian-kernel width for ``gaussian_embedding``. Default value is None.
    merlin_noise : tuple of (str, float)
        Sorted Perceval ``NoiseModel`` fields for ``merlin_fidelity`` only.
        Default value is ``()`` (ideal).
    """

    kind: str
    n_modes: int
    depth: int
    n_photons: int
    complex_dtype: torch.dtype
    v_hom: float = 1.0
    tbu_loss: float = 0.0
    phase_noise: float = 0.0
    shots: int | None = None
    gamma: float | None = None
    merlin_noise: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in KERNEL_KINDS:
            raise ValueError(
                f"kernel kind must be one of {KERNEL_KINDS}, got {self.kind!r}"
            )
        if self.merlin_noise and self.kind != "merlin_fidelity":
            raise ValueError("merlin_noise applies only to the merlin_fidelity kernel")
        if self.kind == "merlin_fidelity" and (
            self.tbu_loss != 0.0 or self.phase_noise != 0.0 or self.v_hom != 1.0
        ):
            raise ValueError(
                "merlin_fidelity models imperfections through merlin_noise only; "
                "tbu_loss, phase_noise and v_hom must keep their ideal values"
            )
        if self.kind == "gaussian_embedding" and self.gamma is None:
            raise ValueError("gaussian_embedding needs gamma")
        if not 0.0 <= self.tbu_loss < 1.0:
            raise ValueError(f"tbu_loss must be in [0, 1), got {self.tbu_loss}")
        if not 0.0 <= self.v_hom <= 1.0:
            raise ValueError(f"v_hom must be in [0, 1], got {self.v_hom}")
        if self.shots is not None and self.shots < 1:
            raise ValueError(f"shots must be positive, got {self.shots}")

    @property
    def is_optical(self) -> bool:
        return self.kind != "gaussian_embedding"

    @property
    def has_unit_diagonal(self) -> bool:
        """True when ``K(x, x) = 1`` holds exactly before shot noise."""
        return not self.is_optical or (
            self.phase_noise == 0.0 and self.tbu_loss == 0.0 and not self.merlin_noise
        )


@cache
def _ryser_tables(n: int) -> tuple[tuple[tuple[int, ...], ...], tuple[int, ...]]:
    masks = tuple(
        tuple((subset >> bit) & 1 for bit in range(n)) for subset in range(1, 1 << n)
    )
    signs = tuple((-1) ** (n - sum(mask)) for mask in masks)
    return masks, signs


def permanent(matrices: torch.Tensor) -> torch.Tensor:
    """Batched permanent with Ryser's formula.

    Parameters
    ----------
    matrices : torch.Tensor
        Shape ``(..., n, n)``, real or complex.

    Returns
    -------
    torch.Tensor
        Shape ``(...)``.
    """
    n = matrices.shape[-1]
    if matrices.shape[-2] != n:
        raise ValueError(
            f"permanent needs square matrices, got {tuple(matrices.shape)}"
        )
    masks_list, signs_list = _ryser_tables(n)
    masks = torch.tensor(masks_list, dtype=matrices.dtype, device=matrices.device)
    signs = torch.tensor(signs_list, dtype=matrices.dtype, device=matrices.device)
    # subset_sums[..., s, i] = sum_{j in subset s} A[i, j]
    subset_sums = torch.einsum("...ij,sj->...si", matrices, masks)
    return (subset_sums.prod(dim=-1) * signs).sum(dim=-1)


@cache
def _permutations(n: int) -> tuple[tuple[int, ...], ...]:
    return tuple(itertools.permutations(range(n)))


def partial_distinguishability_probability(
    matrices: torch.Tensor, v_hom: float
) -> torch.Tensor:
    """Eq. 22 with the uniform overlap model of Eq. 23 (``S_jk = sqrt(V_HOM)``)."""
    n = matrices.shape[-1]
    conjugate = matrices.conj()
    total = torch.zeros(
        matrices.shape[:-2], dtype=matrices.real.dtype, device=matrices.device
    )
    for permutation in _permutations(n):
        moved = sum(1 for a, b in enumerate(permutation) if a != b)
        weight = math.sqrt(v_hom) ** moved
        if weight == 0.0:
            continue
        mixed = matrices * conjugate[..., list(permutation), :]
        total = total + weight * permanent(mixed).real
    return total


def _transition_probability(matrices: torch.Tensor, spec: KernelSpec) -> torch.Tensor:
    if spec.kind == "boson_indistinguishable":
        return permanent(matrices).abs() ** 2
    if spec.kind == "boson_distinguishable":
        return permanent(matrices.abs() ** 2)
    if spec.kind == "boson_partial":
        return partial_distinguishability_probability(matrices, spec.v_hom)
    raise ValueError(f"Not an optical kernel: {spec.kind!r}")


def _optical_columns(
    embedding: torch.Tensor,
    spec: KernelSpec,
    generator: torch.Generator | None,
) -> torch.Tensor:
    theta, phi = angles_from_embedding(embedding)
    if spec.phase_noise > 0.0:
        theta = theta + spec.phase_noise * torch.randn(
            theta.shape, generator=generator, device=theta.device, dtype=theta.dtype
        )
        phi = phi + spec.phase_noise * torch.randn(
            phi.shape, generator=generator, device=phi.device, dtype=phi.dtype
        )
    columns = occupied_columns(
        spec.n_modes, spec.n_photons, dtype=spec.complex_dtype, device=embedding.device
    )
    return propagate_columns(
        theta,
        phi,
        spec.n_modes,
        spec.depth,
        columns,
        tbu_amplitude=math.sqrt(1.0 - spec.tbu_loss),
    )


def kernel_block(
    left: torch.Tensor,
    right: torch.Tensor,
    spec: KernelSpec,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Exact (pre-shot-noise) kernel between two blocks of embeddings.

    Parameters
    ----------
    left, right : torch.Tensor
        Network outputs in [0, 1], shapes ``(a, d)`` and ``(b, d)``.
    spec : KernelSpec
        Kernel definition.
    generator : torch.Generator or None
        Source of phase noise. Default value is None.

    Returns
    -------
    torch.Tensor
        Real tensor of shape ``(a, b)``; entry ``(i, j)`` is ``K(x_i, x_j)``.
    """
    if spec.kind == "gaussian_embedding":
        distances = torch.cdist(left, right) ** 2
        return torch.exp(-spec.gamma * distances)
    if spec.kind == "merlin_fidelity":
        # Imported lazily so the original kernels do not depend on MerLin.
        from .kernels_merlin import merlin_kernel_block

        return merlin_kernel_block(
            left,
            right,
            n_modes=spec.n_modes,
            depth=spec.depth,
            n_photons=spec.n_photons,
            merlin_noise=spec.merlin_noise,
        )

    if spec.phase_noise > 0.0:
        # Each entry is a separate circuit run: fresh noise for both halves.
        n_left, n_right = left.shape[0], right.shape[0]
        left_pairs = left[:, None, :].expand(n_left, n_right, left.shape[1])
        right_pairs = right[None, :, :].expand(n_left, n_right, right.shape[1])
        columns_left = _optical_columns(left_pairs, spec, generator)
        columns_right = _optical_columns(right_pairs, spec, generator)
        matrices = torch.einsum("abki,abkj->abij", columns_left.conj(), columns_right)
    else:
        columns_left = _optical_columns(left, spec, generator)
        columns_right = _optical_columns(right, spec, generator)
        matrices = torch.einsum("aki,bkj->abij", columns_left.conj(), columns_right)
    return _transition_probability(matrices, spec)


def sample_shots(
    probabilities: torch.Tensor, shots: int, generator: torch.Generator | None
) -> torch.Tensor:
    """Empirical estimator ``Binomial(shots, K) / shots`` of every entry (Eq. 18)."""
    clipped = probabilities.detach().clamp(0.0, 1.0)
    counts = torch.binomial(
        torch.full_like(clipped, float(shots)), clipped, generator=generator
    )
    return counts / shots


def _symmetrize_from_upper(block: torch.Tensor) -> torch.Tensor:
    upper = torch.triu(block)
    return upper + torch.triu(block, diagonal=1).transpose(0, 1)


def _finalize_block(
    exact: torch.Tensor,
    spec: KernelSpec,
    diagonal_block: bool,
    generator: torch.Generator | None,
) -> torch.Tensor:
    block = exact
    if diagonal_block:
        block = _symmetrize_from_upper(block)
        if spec.has_unit_diagonal:
            eye = torch.eye(block.shape[0], dtype=block.dtype, device=block.device)
            block = block * (1 - eye) + eye
    if spec.shots is not None:
        noisy = sample_shots(block, spec.shots, generator)
        if diagonal_block:
            noisy = _symmetrize_from_upper(noisy)
        # Straight-through: forward uses the shot estimate, gradient the exact value.
        block = block + (noisy - block).detach()
    return block


def kernel_matrix(
    left: torch.Tensor,
    right: torch.Tensor | None,
    spec: KernelSpec,
    *,
    block_size: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Kernel matrix without gradients, evaluated block by block.

    Parameters
    ----------
    left : torch.Tensor
        Row embeddings, shape ``(a, d)``.
    right : torch.Tensor or None
        Column embeddings, shape ``(b, d)``; ``None`` builds the symmetric Gram
        matrix of ``left`` (upper blocks computed, then mirrored).
    spec : KernelSpec
        Kernel definition.
    block_size : int
        Rows and columns per block.
    generator : torch.Generator or None
        Randomness for phase noise and shots. Default value is None.

    Returns
    -------
    torch.Tensor
        Float64 tensor on the CPU.
    """
    symmetric = right is None
    columns_source = left if symmetric else right
    n_rows, n_cols = left.shape[0], columns_source.shape[0]
    result = torch.zeros((n_rows, n_cols), dtype=torch.float64)
    with torch.no_grad():
        for row_start in range(0, n_rows, block_size):
            row_stop = min(row_start + block_size, n_rows)
            col_begin = row_start if symmetric else 0
            for col_start in range(col_begin, n_cols, block_size):
                col_stop = min(col_start + block_size, n_cols)
                exact = kernel_block(
                    left[row_start:row_stop],
                    columns_source[col_start:col_stop],
                    spec,
                    generator,
                )
                block = _finalize_block(
                    exact, spec, symmetric and row_start == col_start, generator
                )
                block = block.to("cpu", torch.float64)
                result[row_start:row_stop, col_start:col_stop] = block
                if symmetric and col_start != row_start:
                    result[col_start:col_stop, row_start:row_stop] = block.T
    return result


def blockwise_kernel_mse(
    embedding: torch.Tensor,
    labels: torch.Tensor,
    spec: KernelSpec,
    *,
    block_size: int,
    generator: torch.Generator | None = None,
) -> float:
    """Eq. 11 loss and its gradient, with memory independent of ``N_train^2``.

    The loss is the mean over all ``N^2`` entries of ``(K_ij - delta(y_i, y_j))^2``
    (diagonal included, as in the reference code). The gradient with respect to
    the embedding is accumulated one upper block at a time (off-diagonal blocks
    count twice, as the mirrored lower block of the reference implementation),
    then back-propagated once through ``embedding``'s graph.

    Parameters
    ----------
    embedding : torch.Tensor
        Network output with an autograd graph, shape ``(N, d)``.
    labels : torch.Tensor
        Class labels, shape ``(N,)``, on the same device.
    spec : KernelSpec
        Kernel definition.
    block_size : int
        Rows and columns per block.
    generator : torch.Generator or None
        Randomness for phase noise and shots. Default value is None.

    Returns
    -------
    float
        The loss value.
    """
    n_samples = embedding.shape[0]
    detached = embedding.detach().requires_grad_(True)
    normalizer = float(n_samples * n_samples)
    total = 0.0
    for row_start in range(0, n_samples, block_size):
        row_stop = min(row_start + block_size, n_samples)
        for col_start in range(row_start, n_samples, block_size):
            col_stop = min(col_start + block_size, n_samples)
            diagonal_block = row_start == col_start
            exact = kernel_block(
                detached[row_start:row_stop],
                detached[col_start:col_stop],
                spec,
                generator,
            )
            block = _finalize_block(exact, spec, diagonal_block, generator)
            targets = (
                labels[row_start:row_stop, None] == labels[None, col_start:col_stop]
            ).to(block.dtype)
            weight = 1.0 if diagonal_block else 2.0
            squared_error = weight * ((block - targets) ** 2).sum()
            (squared_error / normalizer).backward()
            total += float(squared_error.detach())
    embedding.backward(detached.grad)
    return total / normalizer


__all__ = [
    "KERNEL_KINDS",
    "KernelSpec",
    "blockwise_kernel_mse",
    "kernel_block",
    "kernel_matrix",
    "partial_distinguishability_probability",
    "permanent",
    "sample_shots",
]
