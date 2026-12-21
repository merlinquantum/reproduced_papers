"""Configure paper-local imports for MOLGAN-QRL tests.

The paper folder name contains a hyphen, so it cannot be imported as a
Python package. Tests import ``lib`` modules directly, with the paper root
and the repository root (for ``runtime_lib``) on ``sys.path``.
"""

from __future__ import annotations

import sys
from pathlib import Path

PAPER_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PAPER_ROOT.parent.parent
for entry in (str(PAPER_ROOT), str(REPO_ROOT)):
    if entry not in sys.path:
        sys.path.insert(0, entry)
