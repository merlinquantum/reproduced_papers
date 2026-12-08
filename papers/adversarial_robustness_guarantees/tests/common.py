from __future__ import annotations

import json
import sys
from copy import deepcopy
from pathlib import Path

import pytest

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parent.parent
# The repository root provides ``runtime_lib``; ``papers/`` makes this paper
# importable as the package ``adversarial_robustness_guarantees``.
for _path in (REPO_ROOT, PROJECT_DIR.parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from runtime_lib.cli import build_cli_parser  # noqa: E402
from runtime_lib.config import load_config  # noqa: E402
from runtime_lib.dtypes import resolve_config_dtypes  # noqa: E402

# MNIST is downloaded separately (README, Data), so tests that read it skip on a
# fresh checkout instead of failing.
MNIST_RAW_DIR = (
    REPO_ROOT / "data" / "adversarial_robustness_guarantees" / "mnist" / "MNIST" / "raw"
)
MNIST_FILES = (
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
)
requires_mnist = pytest.mark.skipif(
    not all((MNIST_RAW_DIR / name).is_file() for name in MNIST_FILES),
    reason="MNIST not downloaded (see the README, Data)",
)

_CLI_SCHEMA_PATH = PROJECT_DIR / "cli.json"
_DEFAULTS_PATH = PROJECT_DIR / "configs" / "defaults.json"


def build_project_cli_parser():
    schema_path = _CLI_SCHEMA_PATH
    if not schema_path.exists():
        schema_path = PROJECT_DIR / "configs" / "cli.json"
    schema = json.loads(schema_path.read_text())
    schema.setdefault("arguments", [])
    return build_cli_parser(schema)


def load_project_defaults() -> dict:
    return load_config(_DEFAULTS_PATH)


def load_runtime_ready_config() -> dict:
    cfg = deepcopy(load_project_defaults())
    return resolve_config_dtypes(cfg)


__all__ = [
    "PROJECT_DIR",
    "REPO_ROOT",
    "requires_mnist",
    "build_project_cli_parser",
    "load_project_defaults",
    "load_runtime_ready_config",
]
