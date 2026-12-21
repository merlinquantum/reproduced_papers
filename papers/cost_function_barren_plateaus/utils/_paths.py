"""Make ``cost_function_barren_plateaus`` importable when a utility runs as a script."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PROJECT_DIR.parents[1]
for path in (REPOSITORY_ROOT, PROJECT_DIR.parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
