"""Backbone loading, adapter insertion and the distillation teacher.

Site names follow the Hugging Face Llama module tree:
``model.layers.{i}.self_attn.{q,k,v,o}_proj`` and
``model.layers.{i}.mlp.{gate,up,down}_proj`` with 0-based layer indices
(LOG.md R8: "7th attention layer" is taken as ``model.layers.7`` by default).
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterator
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from runtime_lib.dtypes import dtype_torch

from .adapters import AdaptedLinear, build_adapted_linear
from .compression import PROJECTION_NAMES, load_compressed
from .config_access import require, require_choice

logger = logging.getLogger(__name__)

BACKBONE_SOURCES = ("hf", "svd_compressed")
TEACHER_KINDS = ("none", "self_without_adapters", "hf")
SITE_GROUPS = {
    # Every projection of every block (210 for SmolLM2-135M).
    "all_projections": PROJECTION_NAMES,
    # All projections except the MLP down-projection ("192 sublayers" for
    # Llama-3.1-8B, ED Table 5 row 6).
    "all_except_down_proj": tuple(n for n in PROJECTION_NAMES if n != "down_proj"),
}


def resolve_path(data_root: str | Path, relative: str) -> Path:
    """Resolve a data path relative to the shared data root."""
    path = Path(relative)
    return path if path.is_absolute() else Path(data_root) / path


def require_model_folder(path: Path) -> Path:
    """Return ``path`` if it holds a downloaded model, else fail with the fix.

    Without this check ``from_pretrained`` reads a missing local folder as a
    Hugging Face repo id and raises a misleading ``HFValidationError``.

    Raises
    ------
    FileNotFoundError
        If ``path/config.json`` does not exist.
    """
    if not (path / "config.json").is_file():
        raise FileNotFoundError(
            f"No model at {path}; download the data and weights first "
            "(README, Data section)"
        )
    return path


def load_tokenizer(data_root: str | Path, model_cfg: dict) -> PreTrainedTokenizerBase:
    """Load the tokenizer stored next to the backbone weights."""
    path = require_model_folder(resolve_path(data_root, require(model_cfg, "path")))
    return AutoTokenizer.from_pretrained(str(path), local_files_only=True)


def load_causal_lm(
    data_root: str | Path, model_cfg: dict, device: torch.device
) -> tuple[nn.Module, dict | None]:
    """Load a frozen causal LM described by a ``backbone``/``teacher`` block.

    Parameters
    ----------
    data_root : str or pathlib.Path
        Shared data root.
    model_cfg : dict
        Keys ``source`` ("hf" or "svd_compressed"), ``path`` (HF folder of
        the original weights) and ``torch_dtype``; ``compressed_path`` for
        ``svd_compressed``.
    device : torch.device
        Target device.

    Returns
    -------
    tuple
        ``(model, compression_record or None)``; all parameters frozen and
        the model in eval mode (no dropout in Llama-family models anyway).
    """
    source = require_choice(model_cfg, "source", BACKBONE_SOURCES)
    weights_path = require_model_folder(
        resolve_path(data_root, require(model_cfg, "path"))
    )
    torch_dtype = dtype_torch(require(model_cfg, "torch_dtype"))
    model = AutoModelForCausalLM.from_pretrained(
        str(weights_path), torch_dtype=torch_dtype, local_files_only=True
    )
    record = None
    if source == "svd_compressed":
        record = load_compressed(
            model, resolve_path(data_root, require(model_cfg, "compressed_path"))
        )
    model.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(
        "Loaded backbone source=%s path=%s dtype=%s params=%d",
        source,
        weights_path,
        torch_dtype,
        n_params,
    )
    return model, record


def expand_sites(model: nn.Module, sites: list[str]) -> list[str]:
    """Expand site groups and validate explicit module names.

    Parameters
    ----------
    model : torch.nn.Module
        Backbone.
    sites : list of str
        Explicit module names or group names from :data:`SITE_GROUPS`.

    Returns
    -------
    list of str
        Module names in model order.
    """
    names = dict(model.named_modules())
    expanded: list[str] = []
    for site in sites:
        if site in SITE_GROUPS:
            suffixes = SITE_GROUPS[site]
            expanded.extend(
                name
                for name in names
                if name.startswith("model.layers.") and name.split(".")[-1] in suffixes
            )
        elif site in names:
            expanded.append(site)
        else:
            raise KeyError(f"Adapter site {site!r} not found in the backbone")
    if len(set(expanded)) != len(expanded):
        raise ValueError(f"Duplicate adapter sites: {expanded}")
    return expanded


def insert_adapters(
    model: nn.Module, adapter_cfg: dict, param_dtype: torch.dtype
) -> dict[str, AdaptedLinear]:
    """Wrap the configured projection sites with adapters.

    Parameters
    ----------
    model : torch.nn.Module
        Frozen backbone (modified in place).
    adapter_cfg : dict
        ``adapter`` config block (``type``, ``sites`` and type-specific keys).
    param_dtype : torch.dtype
        Adapter parameter dtype.

    Returns
    -------
    dict
        ``site name -> AdaptedLinear``.
    """
    site_names = expand_sites(model, list(require(adapter_cfg, "sites")))
    device = next(model.parameters()).device
    adapted: dict[str, AdaptedLinear] = {}
    for index, name in enumerate(site_names):
        base = model.get_submodule(name)
        wrapper = build_adapted_linear(base, adapter_cfg, param_dtype, index).to(device)
        parent_name, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent_name), child, wrapper)
        adapted[name] = wrapper
    return adapted


def trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Return the parameters that require gradients (the adapter parameters)."""
    return [p for p in model.parameters() if p.requires_grad]


@contextlib.contextmanager
def adapters_disabled(model: nn.Module) -> Iterator[None]:
    """Temporarily bypass every adapter (teacher = original model)."""
    wrappers = [m for m in model.modules() if isinstance(m, AdaptedLinear)]
    previous = [w.adapters_enabled for w in wrappers]
    for wrapper in wrappers:
        wrapper.adapters_enabled = False
    try:
        yield
    finally:
        for wrapper, state in zip(wrappers, previous):
            wrapper.adapters_enabled = state


class Teacher:
    """Logit provider for online knowledge distillation.

    ``kind="hf"`` loads a separate frozen model (uncompressed SmolLM2-135M for
    the compressed-backbone study). ``kind="self_without_adapters"`` reuses the
    student's frozen weights with adapters bypassed (Llama: the "original
    model" is the unmodified backbone, LOG.md R10), which avoids a second copy
    of the 8B weights. ``kind="none"`` disables distillation.
    """

    def __init__(self, kind: str, model: nn.Module | None, student: nn.Module) -> None:
        if kind not in TEACHER_KINDS:
            raise ValueError(f"teacher.kind must be one of {TEACHER_KINDS}")
        self.kind = kind
        self.model = model
        self.student = student

    @torch.no_grad()
    def logits(self, input_ids: torch.Tensor) -> torch.Tensor | None:
        """Teacher logits for a batch, or None when distillation is off."""
        if self.kind == "none":
            return None
        if self.kind == "hf":
            return self.model(input_ids=input_ids).logits
        with adapters_disabled(self.student):
            return self.student(input_ids=input_ids).logits

    @torch.no_grad()
    def hidden_and_head(
        self, input_ids: torch.Tensor
    ) -> tuple[torch.Tensor, nn.Module] | None:
        """Teacher final hidden states and LM head, or None when distillation is off.

        Used by the chunked loss, which applies the head a slice at a time.
        """
        if self.kind == "none":
            return None
        model = self.model if self.kind == "hf" else self.student
        with contextlib.ExitStack() as stack:
            if self.kind == "self_without_adapters":
                stack.enter_context(adapters_disabled(self.student))
            hidden = model.get_decoder()(input_ids=input_ids).last_hidden_state
        return hidden, model.get_output_embeddings()


def build_teacher(cfg: dict, student: nn.Module, device: torch.device) -> Teacher:
    """Create the teacher described by ``cfg["teacher"]``."""
    kind = require_choice(cfg, "teacher.kind", TEACHER_KINDS)
    model = None
    if kind == "hf":
        model, _ = load_causal_lm(cfg["data_root"], require(cfg, "teacher"), device)
    return Teacher(kind, model, student)
