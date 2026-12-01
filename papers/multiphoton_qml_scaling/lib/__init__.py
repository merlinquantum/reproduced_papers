"""Library package for paper-specific modules."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = next(
    parent
    for parent in Path(__file__).resolve().parents
    if (parent / "runtime_lib").is_dir()
)
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from runtime_lib import config as _shared_config  # noqa: E402

sys.modules[__name__ + ".config"] = _shared_config
config = _shared_config

__all__ = ["config"]
