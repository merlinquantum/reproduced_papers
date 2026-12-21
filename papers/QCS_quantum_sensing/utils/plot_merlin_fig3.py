"""Plot the Phase 4 MerLin adaptation against the qubit per-restart reference.

Usage::

    python papers/QCS_quantum_sensing/utils/plot_merlin_fig3.py \
        --merlin-sweep <outdir/sweeps/p4_merlin_fig3_...> \
        --qubit-sweep <outdir/sweeps/e4e5_fig3_entangled_...>

Both sides use the per-restart, validation-selected test error
(:func:`utils.per_restart_reference.per_restart_test_errors`) so that the
1-restart MerLin runs and the 3-restart qubit runs are compared at the same
selection breadth. Saves ``merlin_fig3_adaptation.png`` in the MerLin sweep
directory and in ``results/``.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from per_restart_reference import per_restart_test_errors  # noqa: E402

PAPER_DIR = Path(__file__).resolve().parents[1]
ROWS = {
    "binary": [
        ("qubit QCS (fixed ent.)", "qubit", "binary_qcs_ent_fixed"),
        ("qubit QCS (trained ent.)", "qubit", "binary_qcs_ent_trained"),
        ("MerLin QCS L=32", "merlin", "binary_merlin_qcs_L32_S1"),
        ("qubit QS Ramsey", "qubit", "binary_qs_ramsey"),
        ("qubit QS entangled", "qubit", "binary_qs_general_angle2"),
        ("MerLin QS L=1", "merlin", "binary_merlin_qs_L1_S32"),
    ],
    "4class": [
        ("qubit QCS (fixed ent.)", "qubit", "4class_qcs_ent_fixed"),
        ("qubit QCS (trained ent.)", "qubit", "4class_qcs_ent_trained"),
        ("MerLin QCS L=64", "merlin", "4class_merlin_qcs_L64_S1"),
        ("qubit QS Ramsey", "qubit", "4class_qs_ramsey"),
        ("qubit QS entangled", "qubit", "4class_qs_general_angle2"),
        ("MerLin QS L=1", "merlin", "4class_merlin_qs_L1_S64"),
    ],
}
TITLES = {"binary": "Binary Logspirals, N = 32", "4class": "4-class Logspirals, N = 64"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--merlin-sweep", type=Path, required=True)
    parser.add_argument("--qubit-sweep", type=Path, required=True)
    args = parser.parse_args()
    sweeps = {"merlin": args.merlin_sweep, "qubit": args.qubit_sweep}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, task in zip(axes, ("binary", "4class")):
        labels, means, stds, colors = [], [], [], []
        for label, source, candidate in ROWS[task]:
            values = np.array(per_restart_test_errors(sweeps[source], candidate))
            labels.append(f"{label}\n(n={values.size})")
            means.append(values.mean())
            stds.append(values.std(ddof=1))
            colors.append("tab:purple" if source == "merlin" else "tab:gray")
        ax.bar(range(len(labels)), means, yerr=stds, capsize=3, color=colors)
        ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right", fontsize=7)
        ax.set_ylabel("Test error (%), per restart")
        ax.set_title(TITLES[task], fontsize=9)
    fig.suptitle(
        "Phase 4 MerLin ADAPTATION (2 photons, 4 modes, PNR) vs qubit reproduction; "
        "reduced-scope validation, simulated, 3 seeds",
        fontsize=8,
    )
    out = args.merlin_sweep / "merlin_fig3_adaptation.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    results = PAPER_DIR / "results"
    results.mkdir(exist_ok=True)
    shutil.copy(out, results / out.name)
    plt.close(fig)


if __name__ == "__main__":
    main()
