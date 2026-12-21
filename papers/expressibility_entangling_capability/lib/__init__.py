"""Library package for paper-specific modules."""

from __future__ import annotations

import sys
from pathlib import Path

# lib/__init__.py -> lib -> <paper> -> papers -> repository root. The template
# uses parents[2] (papers/), which only works when the runtime already put the
# repository root on sys.path.
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from runtime_lib import config as _shared_config  # noqa: E402

sys.modules[__name__ + ".config"] = _shared_config
config = _shared_config

__all__ = ["config"]
