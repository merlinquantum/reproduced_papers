"""Pytest setup: put the repository root and ``papers/`` on ``sys.path``.

``common`` performs the path setup. Importing it here, before any test module
is collected, keeps test imports independent of import order.
"""

import common  # noqa: F401
