"""Stress test: conventional Ramsey sensing with longer interrogation (no computation).

A Ramsey interferometer that lets the phase accumulate for L sensing periods per
shot, with no control pulses in between, has x(u) = cos^2(L u - phi). It is the
QSP sensor with every intermediate rotation set to identity (verified in
review/check_simulator.py, "coherent accumulation"). With S = N / L shots it uses
the same budget N = L * S and the same coherence time per shot as the QCS.

For every task and L, scan the bias phase phi on a fine grid and report the exact
Bayes error (lib.bayes, 4001-point grid; accuracy checked in check_bayes.py).

Run from papers/QCS_quantum_sensing:
    ../../.venv/bin/python review/stress_long_ramsey.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from lib.bayes import bayes_error_binomial  # noqa: E402
from lib.tasks import interval_task_1d  # noqa: E402

N_TOTAL = 64
LAYERS = [1, 2, 4, 8, 16, 32, 64]
PHASES = np.linspace(0, np.pi, 721, endpoint=False)
GRID = np.linspace(0, np.pi / 4, 4001)


def best_over_phase(intervals, num_layers, num_shots):
    errors = [
        bayes_error_binomial(
            np.cos(num_layers * GRID - phi) ** 2, GRID, intervals, num_shots
        )
        for phi in PHASES
    ]
    best = int(np.argmin(errors))
    return 100 * errors[best], float(PHASES[best])


def main():
    out = {}
    tasks = [("unequal", r, False) for r in range(1, 7)] + [
        ("equal", r, True) for r in range(1, 7)
    ]
    print(
        "task        | "
        + " | ".join(f"L={L:>2} S={N_TOTAL // L:>2}" for L in LAYERS)
        + " | best"
    )
    for kind, regions, equal in tasks:
        intervals = interval_task_1d(regions, 10, equal_spacing=equal).class_intervals
        row = {}
        for num_layers in LAYERS:
            row[num_layers] = best_over_phase(
                intervals, num_layers, N_TOTAL // num_layers
            )
        best_layers = min(row, key=lambda k: row[k][0])
        out[f"{kind}_R{regions}"] = {
            str(k): {"error_percent": v[0], "phi": v[1]} for k, v in row.items()
        }
        print(
            f"{kind:7s} R={regions} | "
            + " | ".join(f"{row[L][0]:10.2f}" for L in LAYERS)
            + f" | {row[best_layers][0]:.2f} at L={best_layers}"
        )
    path = Path(__file__).with_name("stress_long_ramsey.json")
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path.name}")


if __name__ == "__main__":
    main()
