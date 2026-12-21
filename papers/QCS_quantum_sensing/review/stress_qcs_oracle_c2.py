"""Oracle QCS (L = 64, S = 1) on the 12 task-complexity tasks of C2 (Figs. 12-13).

Same oracle as stress_qcs_oracle.py (direct optimization of the exact population
Bayes error; capability bound, not the paper's training procedure), with a smaller
budget: 16 restarts x 800 steps per task. Compared with the trained QCS (Phase 3),
the optimized single-period QS and the best long-interrogation Ramsey
(stress_long_ramsey.json).

Run from papers/QCS_quantum_sensing:
    ../../.venv/bin/python review/stress_qcs_oracle_c2.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from lib.tasks import interval_task_1d  # noqa: E402
from stress_qcs_oracle import optimize, rescore_with_lib  # noqa: E402

out = {}
for kind, equal in (("equal", True), ("unequal", False)):
    for regions in range(1, 7):
        iv = interval_task_1d(regions, 10, equal_spacing=equal).class_intervals
        errors, theta, zeta = optimize(iv, 64, 1, 16, 800, seed=100 + regions)
        best = rescore_with_lib(iv, theta, zeta, 1)[16001]
        out[f"{kind}_R{regions}"] = {
            "oracle_best": best,
            "oracle_median": float(100 * sorted(errors)[len(errors) // 2]),
        }
        print(
            f"{kind} R={regions}: oracle best {best:.2f} % median {out[f'{kind}_R{regions}']['oracle_median']:.2f} %",
            flush=True,
        )
Path(__file__).with_name("stress_qcs_oracle_c2.json").write_text(
    json.dumps(out, indent=1)
)
