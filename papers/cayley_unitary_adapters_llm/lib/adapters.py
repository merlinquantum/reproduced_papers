"""Adapters inserted into frozen projection layers.

Cayley Unitary Adapter (CUA, paper eqs. 1, 2 and 5)
---------------------------------------------------
A block-diagonal orthogonal matrix ``Q = ⊕_i Q_i`` acts on the input of a
frozen projection ``W``. Each ``b x b`` block is the Cayley transform of a
real skew-symmetric matrix ``K_i`` with ``b(b-1)/2`` free parameters (the
upper triangle; the paper writes ``n(n-1)/2`` with ``n`` the block size, see
LOG.md X5)::

    Q_i = (I - K_i / 2) (I + K_i / 2)^{-1}

Three regimes reproduce Extended Data Table 1 / Fig. 4:

* ``readout="sign"`` (sign-constrained, QPU compatible, eq. 5):
  ``y = W (|Q x| ⊙ sgn(x))``.
* ``readout="linear"`` ("unitary"): ``y = W (Q x)``.
* ``UnconstrainedBlockDiagonal`` ("unconstrained"): dense ``b x b`` blocks,
  ``y = W (M x)``.

Convention: activations are row vectors in PyTorch, but every block is applied
as a column-vector map ``y_n = Q_n x_n`` (``einsum("...nb,ncb->...nc")``), so
the matrix stored here is exactly the unitary a circuit must apply to the
amplitude-encoded state ``x_n / ||x_n||`` (verified in ``tests/test_qpu.py``).

QPU emulation (paper eqs. 3-4): for power-of-two blocks the magnitude
``|(Q x_n)_k|`` can be replaced by ``sqrt(p_k) ||x_n||`` with ``p_k`` estimated
from ``shots`` multinomial samples of ``|(Q x_n)_k|^2 / ||x_n||^2``, optionally
after a global depolarising channel of strength ``lambda`` and independent
per-qubit readout flips. Emulation is evaluation-only (non-differentiable).

Classical baselines planned in LOG.md "Fair Baseline Plan": LoRA, diagonal
input scale, the unconstrained block-diagonal adapter and fixed (untrained)
controls from Extended Data Table 2.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

READOUTS = ("sign", "linear", "abs")
FIXED_KINDS = (
    "identity",
    "signed_permutation",
    "random_gaussian",
    "random_orthogonal",
    "random_permutation",
)


@dataclass(frozen=True)
class QpuEmulation:
    """Settings of the sampled (QPU-like) readout used at evaluation time.

    Attributes
    ----------
    shots : int
        Number of measurement shots per block and token.
    depolarizing_lambda : float
        Total gate infidelity ``lambda`` of a global depolarising channel
        ``p -> (1 - lambda) p + lambda / b``.
    readout_error : float
        Per-qubit symmetric bit-flip probability applied to the outcome
        distribution before sampling.
    """

    shots: int
    depolarizing_lambda: float = 0.0
    readout_error: float = 0.0


def block_layout(dim: int, block_size: int | str) -> tuple[int, int]:
    """Return ``(block_size, n_blocks)`` for an input dimension.

    Parameters
    ----------
    dim : int
        Input dimension of the target projection.
    block_size : int or "full"
        Block size ``b``; ``"full"`` uses one block of size ``dim`` (the
        "input" row of Extended Data Table 1).

    Returns
    -------
    tuple of int
        Block size and number of blocks. When ``b`` does not divide ``dim``
        the input is zero-padded to ``n_blocks * b`` (LOG.md R5).
    """
    if block_size == "full":
        return dim, 1
    if isinstance(block_size, str) and block_size.isdigit():
        # CLI overrides (--block-size) arrive as strings.
        block_size = int(block_size)
    if not isinstance(block_size, int) or block_size < 2:
        raise ValueError(
            f"block_size must be an int >= 2 or 'full', got {block_size!r}"
        )
    return block_size, math.ceil(dim / block_size)


def cayley_blocks(skew_params: torch.Tensor, block_size: int) -> torch.Tensor:
    """Build Cayley-orthogonal blocks from upper-triangular parameters.

    Parameters
    ----------
    skew_params : torch.Tensor
        Shape ``(n_blocks, b (b - 1) / 2)``.
    block_size : int
        Block size ``b``.

    Returns
    -------
    torch.Tensor
        Shape ``(n_blocks, b, b)``, each block orthogonal.
    """
    n_blocks = skew_params.shape[0]
    rows, cols = torch.triu_indices(block_size, block_size, offset=1)
    upper = skew_params.new_zeros(n_blocks, block_size, block_size)
    upper[:, rows, cols] = skew_params
    skew = upper - upper.transpose(1, 2)
    identity = torch.eye(block_size, dtype=skew.dtype, device=skew.device)
    # (I - K/2) and (I + K/2)^{-1} commute, so Q = solve(I + K/2, I - K/2).
    return torch.linalg.solve(identity + 0.5 * skew, identity - 0.5 * skew)


def _apply_blocks(
    x: torch.Tensor, blocks: torch.Tensor, dim: int, block_size: int
) -> torch.Tensor:
    """Apply ``y_n = B_n x_n`` blockwise to the last axis of ``x``."""
    n_blocks = blocks.shape[0]
    padded_dim = n_blocks * block_size
    if padded_dim != dim:
        x = nn.functional.pad(x, (0, padded_dim - dim))
    sliced = x.reshape(*x.shape[:-1], n_blocks, block_size)
    mapped = torch.einsum("...nb,ncb->...nc", sliced, blocks)
    return mapped.reshape(*x.shape[:-1], padded_dim)[..., :dim]


def _readout_flip_matrix(
    n_qubits: int, error: float, like: torch.Tensor
) -> torch.Tensor:
    """Confusion matrix of independent symmetric per-qubit bit flips."""
    single = like.new_tensor([[1.0 - error, error], [error, 1.0 - error]])
    matrix = like.new_ones(1, 1)
    for _ in range(n_qubits):
        matrix = torch.kron(matrix, single)
    return matrix


def sample_shot_histogram(
    probabilities: torch.Tensor,
    shots: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Multinomial outcome counts for ``shots`` measurements of every row.

    Drawn as a chain of conditional binomials,
    ``c_k ~ Binomial(N - sum_{j<k} c_j, p_k / (1 - sum_{j<k} p_j))``, which is
    exactly the multinomial distribution. Memory and time scale with the number
    of outcomes, not with ``shots`` (sampling 8,192 individual shots for every
    block of every token of a Llama window needed ~79 GiB).

    Parameters
    ----------
    probabilities : torch.Tensor
        ``(rows, outcomes)``, non-negative, each row summing to 1.
    shots : int
        Measurements per row.
    generator : torch.Generator, optional
        RNG for the binomial draws. Default value is None (global RNG).

    Returns
    -------
    torch.Tensor
        Counts ``(rows, outcomes)`` in the dtype of ``probabilities``; each row
        sums to ``shots``.
    """
    remaining_shots = torch.full_like(probabilities[:, 0], float(shots))
    remaining_probability = torch.ones_like(remaining_shots)
    histogram = torch.zeros_like(probabilities)
    for outcome in range(probabilities.shape[1] - 1):
        conditional = (
            probabilities[:, outcome] / remaining_probability.clamp_min(1e-30)
        ).clamp(0.0, 1.0)
        counts = torch.binomial(remaining_shots, conditional, generator=generator)
        histogram[:, outcome] = counts
        remaining_shots = remaining_shots - counts
        remaining_probability = remaining_probability - probabilities[:, outcome]
    histogram[:, -1] = remaining_shots
    return histogram


def emulate_qpu_magnitudes(
    x: torch.Tensor,
    blocks: torch.Tensor,
    dim: int,
    block_size: int,
    emulation: QpuEmulation,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sampled estimate of ``|Q x|`` following paper eqs. 3-4.

    Parameters
    ----------
    x : torch.Tensor
        Activations, last axis of size ``dim``.
    blocks : torch.Tensor
        Orthogonal blocks ``(n_blocks, b, b)``.
    dim, block_size : int
        Layout from :func:`block_layout`.
    emulation : QpuEmulation
        Shot count and noise settings.
    generator : torch.Generator, optional
        RNG for the shot sampling. Default value is None (global RNG).

    Returns
    -------
    torch.Tensor
        ``sqrt(c_k / N) * ||x_n||`` per entry, same shape as ``x``.
    """
    n_qubits = int(round(math.log2(block_size)))
    if 2**n_qubits != block_size:
        raise ValueError(
            f"QPU emulation needs a power-of-two block size, got {block_size}"
        )
    n_blocks = blocks.shape[0]
    padded_dim = n_blocks * block_size
    if padded_dim != dim:
        x = nn.functional.pad(x, (0, padded_dim - dim))
    sliced = x.reshape(-1, n_blocks, block_size)
    norms = sliced.norm(dim=-1, keepdim=True)
    amplitudes = torch.einsum("tnb,ncb->tnc", sliced, blocks)
    probabilities = (amplitudes / norms.clamp_min(1e-30)) ** 2
    totals = probabilities.sum(-1, keepdim=True)
    # An all-zero slice has no state to prepare; any distribution works since
    # the estimate is multiplied by ||x_n|| = 0 afterwards.
    probabilities = torch.where(
        totals > 0, probabilities / totals.clamp_min(1e-30), 1.0 / block_size
    )
    if emulation.depolarizing_lambda > 0:
        lam = emulation.depolarizing_lambda
        probabilities = (1.0 - lam) * probabilities + lam / block_size
    if emulation.readout_error > 0:
        confusion = _readout_flip_matrix(
            n_qubits, emulation.readout_error, probabilities
        )
        probabilities = probabilities @ confusion.T
    flat = probabilities.reshape(-1, block_size).clamp_min(0.0)
    histogram = sample_shot_histogram(flat, emulation.shots, generator)
    # The paper clips probabilities to [1e-12, 1] before the square root.
    estimate = (histogram / emulation.shots).clamp(1e-12, 1.0).sqrt()
    magnitudes = estimate.reshape(sliced.shape) * norms
    return magnitudes.reshape(*x.shape[:-1], padded_dim)[..., :dim]


class _BlockTransform(nn.Module):
    """Shared readout logic for block-diagonal input transforms."""

    def __init__(self, dim: int, block_size: int | str, readout: str) -> None:
        super().__init__()
        if readout not in READOUTS:
            raise ValueError(f"readout must be one of {READOUTS}, got {readout!r}")
        self.dim = dim
        self.block_size, self.n_blocks = block_layout(dim, block_size)
        self.readout = readout
        self.emulation: QpuEmulation | None = None
        self.emulation_generator: torch.Generator | None = None

    def blocks(self) -> torch.Tensor:  # pragma: no cover - abstract
        raise NotImplementedError

    def compute_dtype(self) -> torch.dtype:  # pragma: no cover - abstract
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x = x.to(self.compute_dtype())
        blocks = self.blocks()
        if self.emulation is not None:
            if self.readout == "linear":
                raise ValueError("QPU emulation needs readout 'sign' or 'abs'")
            magnitudes = emulate_qpu_magnitudes(
                x,
                blocks,
                self.dim,
                self.block_size,
                self.emulation,
                self.emulation_generator,
            )
        else:
            mapped = _apply_blocks(x, blocks, self.dim, self.block_size)
            if self.readout == "linear":
                return mapped.to(input_dtype)
            magnitudes = mapped.abs()
        if self.readout == "sign":
            # Eq. 5: restore the polarity of the *input* activations.
            magnitudes = magnitudes * torch.sign(x)
        return magnitudes.to(input_dtype)


class CayleyBlockDiagonal(_BlockTransform):
    """Trainable Cayley block-diagonal orthogonal transform (the CUA core).

    Parameters
    ----------
    dim : int
        Input dimension of the target projection.
    block_size : int or "full"
        Block size ``b`` (4 = two qubits) or ``"full"``.
    readout : {"sign", "linear", "abs"}
        Output map, see the module docstring.
    param_dtype : torch.dtype
        Dtype of the skew parameters and of the adapter computation
        (float64 for Llama in the paper).
    """

    def __init__(
        self,
        dim: int,
        block_size: int | str,
        readout: str,
        param_dtype: torch.dtype,
    ) -> None:
        super().__init__(dim, block_size, readout)
        n_params = self.block_size * (self.block_size - 1) // 2
        # K = 0 gives Q = I: the adapter starts as the identity map, which
        # reproduces the backbone exactly (Extended Data Table 2, "Identity").
        self.skew_params = nn.Parameter(
            torch.zeros(self.n_blocks, n_params, dtype=param_dtype)
        )

    def blocks(self) -> torch.Tensor:
        return cayley_blocks(self.skew_params, self.block_size)

    def compute_dtype(self) -> torch.dtype:
        return self.skew_params.dtype


class UnconstrainedBlockDiagonal(_BlockTransform):
    """Dense trainable ``b x b`` blocks initialised at the identity.

    This is the "unconstrained" regime of Extended Data Table 1 and the
    unconstrained classical baseline of the fair-baseline plan.
    """

    def __init__(
        self,
        dim: int,
        block_size: int | str,
        readout: str,
        param_dtype: torch.dtype,
    ) -> None:
        super().__init__(dim, block_size, readout)
        eye = torch.eye(self.block_size, dtype=param_dtype)
        self.block_matrices = nn.Parameter(eye.repeat(self.n_blocks, 1, 1))

    def blocks(self) -> torch.Tensor:
        return self.block_matrices

    def compute_dtype(self) -> torch.dtype:
        return self.block_matrices.dtype


def fixed_blocks(
    kind: str, n_blocks: int, block_size: int, generator: torch.Generator
) -> torch.Tensor:
    """Untrained control blocks of Extended Data Table 2.

    Parameters
    ----------
    kind : str
        One of :data:`FIXED_KINDS`.
    n_blocks, block_size : int
        Layout.
    generator : torch.Generator
        Seeded RNG (the paper reports mean ± s.d. over 3 seeds).

    Returns
    -------
    torch.Tensor
        Shape ``(n_blocks, b, b)`` in float64.

    Notes
    -----
    "Signed permutation (diag ±1)" reproduces the identity row exactly in the
    paper (35.27 ± 0.00). Under the sign readout ``|D x| ⊙ sgn(x) = x`` for
    any diagonal ``D = diag(±1)``, which is why the controls are applied with
    the same eq.-5 readout as the learned adapter. Random Gaussian blocks use
    entries ``N(0, 1/b)`` so that norms are preserved in expectation (scale
    not stated in the paper).
    """
    eye = torch.eye(block_size, dtype=torch.float64)
    if kind == "identity":
        return eye.repeat(n_blocks, 1, 1)
    if kind == "signed_permutation":
        signs = torch.randint(0, 2, (n_blocks, block_size), generator=generator) * 2 - 1
        return torch.diag_embed(signs.to(torch.float64))
    if kind == "random_gaussian":
        return torch.randn(
            n_blocks, block_size, block_size, generator=generator, dtype=torch.float64
        ) / math.sqrt(block_size)
    if kind == "random_orthogonal":
        gaussian = torch.randn(
            n_blocks, block_size, block_size, generator=generator, dtype=torch.float64
        )
        q, r = torch.linalg.qr(gaussian)
        # Sign fix makes the distribution Haar on O(b).
        return q * torch.sign(torch.diagonal(r, dim1=-2, dim2=-1)).unsqueeze(-2)
    if kind == "random_permutation":
        perms = torch.stack(
            [torch.randperm(block_size, generator=generator) for _ in range(n_blocks)]
        )
        return eye[perms]
    raise ValueError(f"fixed kind must be one of {FIXED_KINDS}, got {kind!r}")


class FixedBlockDiagonal(_BlockTransform):
    """Non-trainable block-diagonal control applied with the same readout."""

    def __init__(
        self,
        dim: int,
        block_size: int | str,
        readout: str,
        kind: str,
        seed: int,
        param_dtype: torch.dtype,
    ) -> None:
        super().__init__(dim, block_size, readout)
        generator = torch.Generator().manual_seed(seed)
        matrices = fixed_blocks(kind, self.n_blocks, self.block_size, generator)
        self.register_buffer("fixed_matrices", matrices.to(param_dtype))
        self.kind = kind

    def blocks(self) -> torch.Tensor:
        return self.fixed_matrices

    def compute_dtype(self) -> torch.dtype:
        return self.fixed_matrices.dtype


class DiagonalScale(nn.Module):
    """Trainable per-feature input scale ``x -> s ⊙ x`` (IA3-like baseline)."""

    def __init__(self, dim: int, param_dtype: torch.dtype) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim, dtype=param_dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x.to(self.scale.dtype) * self.scale).to(x.dtype)


class LowRankUpdate(nn.Module):
    """LoRA update ``x -> B A x`` added to the frozen projection output.

    ``A`` uses the Kaiming-uniform init of the LoRA reference implementation
    and ``B`` starts at zero, so the update starts at zero. The scaling
    ``alpha / r`` is fixed to 1; the learning-rate grid absorbs the scale.
    """

    def __init__(
        self, in_features: int, out_features: int, rank: int, param_dtype: torch.dtype
    ) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError(f"LoRA rank must be >= 1, got {rank}")
        self.lora_a = nn.Parameter(torch.empty(rank, in_features, dtype=param_dtype))
        self.lora_b = nn.Parameter(torch.zeros(out_features, rank, dtype=param_dtype))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        update = x.to(self.lora_a.dtype) @ self.lora_a.T @ self.lora_b.T
        return update.to(x.dtype)


class AdaptedLinear(nn.Module):
    """Frozen projection with an optional input transform and LoRA update.

    ``forward(x) = base(transform(x)) + lora(x)`` while adapters are enabled,
    and ``base(x)`` while disabled (used for the self-distillation teacher).

    Parameters
    ----------
    base : torch.nn.Module
        Frozen projection with ``in_features`` and ``out_features``.
    input_transform : torch.nn.Module or None
        Map applied to the projection input. Default value is None.
    output_update : torch.nn.Module or None
        Additive update computed from the projection input. Default value is
        None.
    """

    def __init__(
        self,
        base: nn.Module,
        input_transform: nn.Module | None = None,
        output_update: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.base = base
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.input_transform = input_transform
        self.output_update = output_update
        self.adapters_enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.adapters_enabled:
            return self.base(x)
        transformed = self.input_transform(x) if self.input_transform is not None else x
        out = self.base(transformed)
        if self.output_update is not None:
            out = out + self.output_update(x)
        return out


ADAPTER_TYPES = (
    "cayley_bdu",
    "unconstrained_bdu",
    "fixed_bdu",
    "lora",
    "diagonal_scale",
    "photonic_bdu",
    "none",
)


def build_adapted_linear(
    base: nn.Module,
    adapter_cfg: dict,
    param_dtype: torch.dtype,
    site_index: int,
) -> AdaptedLinear:
    """Wrap one projection according to the ``adapter`` config block.

    Parameters
    ----------
    base : torch.nn.Module
        Frozen projection.
    adapter_cfg : dict
        ``adapter`` section of the resolved config. Required keys depend on
        ``type``: ``block_size`` and ``readout`` for block adapters, plus
        ``fixed_kind`` and ``fixed_seed`` for ``fixed_bdu``; ``init_skew_std``
        and ``fixed_seed`` for ``cayley_bdu`` (0.0 = identity start, the paper's
        choice; > 0 draws the skew parameters from N(0, std^2), seeded by
        ``fixed_seed``); ``rank`` for ``lora``; ``photonic_blocks`` and
        ``readout`` for ``photonic_bdu`` (Phase 4 MerLin adaptation, see
        ``lib/photonic_adapter_merlin.py``).
    param_dtype : torch.dtype
        Adapter parameter / compute dtype.
    site_index : int
        Position of the site in the insertion list; offsets the fixed-control
        seed so different layers get different random blocks.

    Returns
    -------
    AdaptedLinear
        The wrapped projection.
    """
    kind = adapter_cfg["type"]
    if kind not in ADAPTER_TYPES:
        raise ValueError(f"adapter.type must be one of {ADAPTER_TYPES}, got {kind!r}")
    dim = base.in_features
    if kind == "cayley_bdu":
        transform = CayleyBlockDiagonal(
            dim, adapter_cfg["block_size"], adapter_cfg["readout"], param_dtype
        )
        init_skew_std = float(adapter_cfg["init_skew_std"])
        if init_skew_std > 0:
            # Known-answer diagnostic only (LOG.md, 2026-12-03): start from a
            # random rotation so training has a reachable target (K = 0).
            generator = torch.Generator().manual_seed(
                int(adapter_cfg["fixed_seed"]) + 1000 * site_index
            )
            with torch.no_grad():
                transform.skew_params.copy_(
                    torch.randn(
                        transform.skew_params.shape,
                        generator=generator,
                        dtype=torch.float64,
                    )
                    * init_skew_std
                )
        return AdaptedLinear(base, input_transform=transform)
    if kind == "photonic_bdu":
        # Phase 4 MerLin adaptation; imported lazily so the paper's adapters do
        # not depend on MerLin.
        from .photonic_adapter_merlin import PhotonicBlockDiagonal, parse_block_specs

        transform = PhotonicBlockDiagonal(
            dim,
            parse_block_specs(adapter_cfg["photonic_blocks"]),
            adapter_cfg["readout"],
            param_dtype,
        )
        return AdaptedLinear(base, input_transform=transform)
    if kind == "unconstrained_bdu":
        transform = UnconstrainedBlockDiagonal(
            dim, adapter_cfg["block_size"], adapter_cfg["readout"], param_dtype
        )
        return AdaptedLinear(base, input_transform=transform)
    if kind == "fixed_bdu":
        transform = FixedBlockDiagonal(
            dim,
            adapter_cfg["block_size"],
            adapter_cfg["readout"],
            adapter_cfg["fixed_kind"],
            int(adapter_cfg["fixed_seed"]) + 1000 * site_index,
            param_dtype,
        )
        return AdaptedLinear(base, input_transform=transform)
    if kind == "lora":
        update = LowRankUpdate(
            dim, base.out_features, int(adapter_cfg["rank"]), param_dtype
        )
        return AdaptedLinear(base, output_update=update)
    if kind == "diagonal_scale":
        return AdaptedLinear(base, input_transform=DiagonalScale(dim, param_dtype))
    return AdaptedLinear(base)
