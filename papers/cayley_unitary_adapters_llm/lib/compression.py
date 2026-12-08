"""Substitute for the CompactifAI-compressed SmolLM2 backbone (experiment S0).

The paper compresses SmolLM2-135M to 94.8M parameters with CompactifAI
(matrix-product-operator truncation of the 210 projections; private method and
checkpoint, LOG.md R1). This module builds an open stand-in: every projection
``W (out x in)`` is replaced by its rank-``r`` truncated SVD ``W ≈ U_r S_r V_r^T``
stored as two linear maps (a two-core MPO). No healing / retraining is applied
("compressed baseline" is evaluated directly).

Two rank allocations exist:

* ``uniform_fraction``: ranks keep the same share of every projection's dense
  parameter count so that the total matches ``target_total_params`` (the
  paper's 94.8M). At that size the no-healing SVD destroys the model (S0, word
  PPL 1.6e9), see LOG.md "S0 result".
* ``uniform_rank_fraction``: every projection keeps ``round(rho * min(out, in))``
  singular values. Used to match the paper's *degradation* (compressed /
  original WikiText PPL = 35.31 / 24.10) instead of its parameter count (user
  decision 2026-11-26). The factor count ``r * (out + in)`` is reported as the
  parameter count even when it exceeds the dense count.

The resulting backbone is labelled ``substitute-backbone`` everywhere.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn

logger = logging.getLogger(__name__)

PROJECTION_NAMES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
RANK_ALLOCATIONS = ("uniform_fraction", "uniform_rank_fraction")


class LowRankLinear(nn.Module):
    """Linear map ``x -> second(first(x))`` with an inner rank ``r``.

    Parameters
    ----------
    in_features, out_features, rank : int
        Shapes of the factorisation.
    bias : bool
        Whether the outer map has a bias.
    dtype : torch.dtype
        Parameter dtype.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        bias: bool,
        dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.first = nn.Linear(in_features, rank, bias=False, dtype=dtype)
        self.second = nn.Linear(rank, out_features, bias=bias, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.second(self.first(x))


def projection_modules(model: nn.Module) -> dict[str, nn.Linear]:
    """Return the decoder projections ``model.layers.{i}.{attn|mlp}.*_proj``."""
    found = {
        name: module
        for name, module in model.named_modules()
        if name.split(".")[-1] in PROJECTION_NAMES and isinstance(module, nn.Linear)
    }
    if not found:
        raise ValueError("No decoder projections found to compress")
    return found


def _rank_for_fraction(out_features: int, in_features: int, fraction: float) -> int:
    full = out_features * in_features
    rank = int(round(fraction * full / (out_features + in_features)))
    return max(1, min(rank, min(out_features, in_features)))


def uniform_fraction_ranks(
    shapes: dict[str, tuple[int, int]], target_projection_params: int
) -> tuple[dict[str, int], float]:
    """Ranks that keep the same parameter fraction in every projection.

    Parameters
    ----------
    shapes : dict
        ``name -> (out_features, in_features)``.
    target_projection_params : int
        Parameter budget for all compressed projections together.

    Returns
    -------
    tuple
        ``(ranks, fraction)`` where ``fraction`` is the retained share of each
        projection's dense parameter count (found by bisection).
    """

    def total(fraction: float) -> int:
        return sum(
            _rank_for_fraction(o, i, fraction) * (o + i) for o, i in shapes.values()
        )

    low, high = 0.0, 1.0
    for _ in range(60):
        middle = 0.5 * (low + high)
        if total(middle) > target_projection_params:
            high = middle
        else:
            low = middle
    fraction = low
    ranks = {
        name: _rank_for_fraction(o, i, fraction) for name, (o, i) in shapes.items()
    }
    return ranks, fraction


def _set_submodule(model: nn.Module, name: str, module: nn.Module) -> None:
    parent_name, _, child = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    setattr(parent, child, module)


def uniform_rank_fraction_ranks(
    shapes: dict[str, tuple[int, int]], rank_fraction: float
) -> dict[str, int]:
    """Ranks that keep the same share of every projection's full rank.

    Parameters
    ----------
    shapes : dict
        ``name -> (out_features, in_features)``.
    rank_fraction : float
        Retained share ``rho`` of ``min(out_features, in_features)``, in (0, 1].

    Returns
    -------
    dict
        ``name -> rank`` with ``rank = max(1, round(rho * min(out, in)))``.
    """
    if not 0.0 < rank_fraction <= 1.0:
        raise ValueError(f"rank_fraction must be in (0, 1], got {rank_fraction}")
    return {
        name: max(1, int(round(rank_fraction * min(o, i))))
        for name, (o, i) in shapes.items()
    }


def compress_projections_svd(
    model: nn.Module,
    rank_allocation: str,
    target_total_params: int | None = None,
    rank_fraction: float | None = None,
) -> dict:
    """Replace every projection by its truncated SVD.

    Parameters
    ----------
    model : torch.nn.Module
        Hugging Face causal LM (modified in place).
    rank_allocation : str
        ``"uniform_fraction"`` (needs ``target_total_params``) or
        ``"uniform_rank_fraction"`` (needs ``rank_fraction``).
    target_total_params : int or None
        Desired total parameter count (94.8M in the paper). Default value is
        None.
    rank_fraction : float or None
        Retained share of each projection's full rank. Default value is None.

    Returns
    -------
    dict
        Compression record: ranks, allocation settings, parameter counts.

    Raises
    ------
    ValueError
        If the allocation is unknown or its required setting is missing.
    """
    if rank_allocation not in RANK_ALLOCATIONS:
        raise ValueError(f"rank_allocation must be one of {RANK_ALLOCATIONS}")
    projections = projection_modules(model)
    total_before = sum(p.numel() for p in model.parameters())
    shapes = {name: tuple(m.weight.shape) for name, m in projections.items()}
    fraction = None
    if rank_allocation == "uniform_fraction":
        if target_total_params is None or rank_fraction is not None:
            raise ValueError(
                "uniform_fraction needs target_total_params and no rank_fraction"
            )
        projection_params = sum(m.weight.numel() for m in projections.values())
        other_params = total_before - projection_params
        target_projection = target_total_params - other_params
        if target_projection <= 0:
            raise ValueError(
                f"Target {target_total_params} is below the non-projection parameter "
                f"count {other_params}"
            )
        ranks, fraction = uniform_fraction_ranks(shapes, target_projection)
    else:
        if rank_fraction is None or target_total_params is not None:
            raise ValueError(
                "uniform_rank_fraction needs rank_fraction and no target_total_params"
            )
        ranks = uniform_rank_fraction_ranks(shapes, float(rank_fraction))
    for name, module in projections.items():
        weight = module.weight.detach().to(torch.float32)
        u, s, vh = torch.linalg.svd(weight, full_matrices=False)
        rank = ranks[name]
        root_s = s[:rank].sqrt()
        low_rank = LowRankLinear(
            module.in_features,
            module.out_features,
            rank,
            bias=module.bias is not None,
            dtype=module.weight.dtype,
        ).to(module.weight.device)
        with torch.no_grad():
            # Split the singular values symmetrically between the two factors.
            low_rank.first.weight.copy_(
                (root_s[:, None] * vh[:rank]).to(module.weight.dtype)
            )
            low_rank.second.weight.copy_(
                (u[:, :rank] * root_s[None, :]).to(module.weight.dtype)
            )
            if module.bias is not None:
                low_rank.second.bias.copy_(module.bias)
        _set_submodule(model, name, low_rank)
    total_after = sum(p.numel() for p in model.parameters())
    record = {
        "method": "truncated_svd",
        "rank_allocation": rank_allocation,
        "retained_fraction": fraction,
        "rank_fraction": None if rank_fraction is None else float(rank_fraction),
        "target_total_params": None
        if target_total_params is None
        else int(target_total_params),
        "total_params_before": int(total_before),
        "total_params_after": int(total_after),
        "n_projections": len(projections),
        "ranks": ranks,
    }
    logger.info(
        "Compressed %d projections by truncated SVD (%s): params %d -> %d "
        "(target %s, param fraction %s, rank fraction %s)",
        len(projections),
        rank_allocation,
        total_before,
        total_after,
        target_total_params,
        fraction,
        rank_fraction,
    )
    return record


def save_compressed(model: nn.Module, record: dict, directory: Path) -> list[Path]:
    """Save the low-rank factors and the compression record.

    Returns the written file paths (``factors.safetensors``,
    ``compression.json``).
    """
    directory.mkdir(parents=True, exist_ok=True)
    tensors = {
        f"{name}.{part}": getattr(module, part).weight.detach().contiguous().cpu()
        for name, module in model.named_modules()
        if isinstance(module, LowRankLinear)
        for part in ("first", "second")
    }
    factors_path = directory / "factors.safetensors"
    save_file(tensors, str(factors_path))
    record_path = directory / "compression.json"
    record_path.write_text(
        json.dumps(record, indent=2, sort_keys=True), encoding="utf-8"
    )
    return [factors_path, record_path]


def load_compressed(model: nn.Module, directory: Path) -> dict:
    """Apply saved low-rank factors to a freshly loaded original backbone.

    Parameters
    ----------
    model : torch.nn.Module
        The uncompressed backbone the factors were computed from.
    directory : pathlib.Path
        Folder written by :func:`save_compressed`.

    Returns
    -------
    dict
        The compression record.
    """
    record_path = directory / "compression.json"
    factors_path = directory / "factors.safetensors"
    if not record_path.exists() or not factors_path.exists():
        raise FileNotFoundError(
            f"Compressed backbone not found in {directory}: run the compress_backbone "
            "experiment first (configs/s0_compress_smollm2_original.json)"
        )
    record = json.loads(record_path.read_text(encoding="utf-8"))
    tensors = load_file(str(factors_path))
    projections = projection_modules(model)
    for name, module in projections.items():
        rank = int(record["ranks"][name])
        low_rank = LowRankLinear(
            module.in_features,
            module.out_features,
            rank,
            bias=module.bias is not None,
            dtype=module.weight.dtype,
        )
        with torch.no_grad():
            low_rank.first.weight.copy_(tensors[f"{name}.first"])
            low_rank.second.weight.copy_(tensors[f"{name}.second"])
            if module.bias is not None:
                low_rank.second.bias.copy_(module.bias)
        _set_submodule(model, name, low_rank.to(module.weight.device))
    return record
