"""Per-restart test error of a sweep candidate (Phase 4 comparison reference).

Usage::

    python papers/QCS_quantum_sensing/utils/per_restart_reference.py <sweep_dir> <candidate> [...]

For every run of ``candidate`` in ``sweep_dir`` and every restart, take the round
with the best validation accuracy (first on ties) and report its test error %.
Prints the mean and sample std over all (seed, restart) pairs. Values come from
``metrics.json`` only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def per_restart_test_errors(sweep_dir: Path, candidate: str) -> list[float]:
    """Test error % of the validation-best round of each restart of ``candidate``."""
    errors = []
    for metrics_path in sorted(
        sweep_dir.glob(f"runs/{candidate}_s*/run_*/metrics.json")
    ):
        candidates = json.loads(metrics_path.read_text(encoding="utf-8"))["candidates"]
        for restart in sorted({c["restart"] for c in candidates}):
            rounds = [c for c in candidates if c["restart"] == restart]
            best = max(rounds, key=lambda c: c["validation_accuracy"])
            errors.append(100 * (1 - best["test_accuracy"]))
    return errors


def main() -> None:
    sweep_dir = Path(sys.argv[1])
    for candidate in sys.argv[2:]:
        values = np.array(per_restart_test_errors(sweep_dir, candidate))
        print(
            f"{candidate}: {values.mean():.2f} ± {values.std(ddof=1):.2f} (n = {values.size})"
        )


if __name__ == "__main__":
    main()
