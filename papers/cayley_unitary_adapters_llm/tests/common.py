from __future__ import annotations

import json
import sys
from copy import deepcopy
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from runtime_lib.cli import build_cli_parser  # noqa: E402
from runtime_lib.config import load_config  # noqa: E402
from runtime_lib.data_paths import resolve_data_root  # noqa: E402
from runtime_lib.dtypes import resolve_config_dtypes  # noqa: E402

_CLI_SCHEMA_PATH = PROJECT_DIR / "cli.json"
_DEFAULTS_PATH = PROJECT_DIR / "configs" / "defaults.json"
PAPER_DATA_DIR = REPO_ROOT / "data" / "cayley_unitary_adapters_llm"
SMOLLM2_DIR = PAPER_DATA_DIR / "smollm2-135m"


def build_project_cli_parser():
    schema = json.loads(_CLI_SCHEMA_PATH.read_text())
    schema.setdefault("arguments", [])
    return build_cli_parser(schema)


def load_project_defaults() -> dict:
    return load_config(_DEFAULTS_PATH)


def load_runtime_ready_config() -> dict:
    cfg = deepcopy(load_project_defaults())
    cfg["data_root"] = str(resolve_data_root(cfg["data_root"], PROJECT_DIR))
    return resolve_config_dtypes(cfg)


def tiny_llama(vocab_size: int = 49152, hidden: int = 32, layers: int = 2):
    """Tiny random Llama-architecture causal LM for fast tests."""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=hidden,
        intermediate_size=2 * hidden,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        tie_word_embeddings=True,
    )
    model = LlamaForCausalLM(config)
    model.eval()
    return model


__all__ = [
    "PAPER_DATA_DIR",
    "PROJECT_DIR",
    "REPO_ROOT",
    "SMOLLM2_DIR",
    "build_project_cli_parser",
    "load_project_defaults",
    "load_runtime_ready_config",
    "tiny_llama",
]
