from __future__ import annotations

import json
import sys
from copy import deepcopy
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parent.parent
for _path in (REPO_ROOT, PROJECT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from runtime_lib.cli import build_cli_parser  # noqa: E402
from runtime_lib.config import deep_update, load_config  # noqa: E402
from runtime_lib.data_paths import resolve_data_root  # noqa: E402
from runtime_lib.dtypes import resolve_config_dtypes  # noqa: E402

_CLI_SCHEMA_PATH = PROJECT_DIR / "cli.json"
_CONFIG_DIR = PROJECT_DIR / "configs"
_DEFAULTS_PATH = _CONFIG_DIR / "defaults.json"


def build_project_cli_parser():
    schema = json.loads(_CLI_SCHEMA_PATH.read_text())
    schema.setdefault("arguments", [])
    return build_cli_parser(schema)


def load_project_defaults() -> dict:
    return load_config(_DEFAULTS_PATH)


def load_runtime_ready_config(config_name: str | None = None) -> dict:
    """Return defaults (optionally overlaid by a named config) as the runner sees them."""
    cfg = deepcopy(load_project_defaults())
    if config_name is not None:
        cfg = deep_update(cfg, load_config(_CONFIG_DIR / f"{config_name}.json"))
    cfg["data_root"] = str(resolve_data_root(None, PROJECT_DIR))
    return resolve_config_dtypes(cfg)


def mnist_is_available() -> bool:
    from lib.data import mnist_root

    raw_dir = mnist_root(resolve_data_root(None, PROJECT_DIR)) / "MNIST" / "raw"
    return (raw_dir / "train-images-idx3-ubyte").exists()


__all__ = [
    "PROJECT_DIR",
    "REPO_ROOT",
    "build_project_cli_parser",
    "load_project_defaults",
    "load_runtime_ready_config",
    "mnist_is_available",
]
