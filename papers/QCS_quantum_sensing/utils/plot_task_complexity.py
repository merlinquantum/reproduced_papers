"""Plot the task-complexity reproduction (Fig. 12b equal regions, Fig. 13 unequal).

Usage::

    python papers/QCS_quantum_sensing/utils/plot_task_complexity.py \
        --sweep-dir <outdir/sweeps/e2_fig12_equal_regions_...> --name fig12_equal_regions

Reads the sweep's ``summary.json``: candidates ``R<r>_qcs_L64_S1`` (QCS, exact Bayes
error of the validation-selected top-k) and ``R<r>_qs_ramsey_bayes`` (analytic
Ramsey QS at N = 64). For equal regions it overlays the paper's linear fits
(Eq. B37): ``E_QS ~ 6.3 (2R - 1) %`` and ``E_QCS ~ 1.5 (2R - 1) %``. Saves
``<name>.png`` in the sweep directory and in ``results/``.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PAPER_DIR = Path(__file__).resolve().parents[1]
LABEL = "partial RED-tier run (3 restarts x 2 rounds x 40 epochs, 3 seeds)"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sweep-dir", type=Path, required=True)
    parser.add_argument("--name", required=True, help="Output file stem")
    parser.add_argument(
        "--paper-fit", action="store_true", help="Overlay the paper's Eq. B37 fits"
    )
    args = parser.parse_args()
    summary = json.loads((args.sweep_dir / "summary.json").read_text(encoding="utf-8"))

    qcs, qs = [], []
    for name, row in summary["candidates"].items():
        regions = int(re.match(r"R(\d+)_", name).group(1))
        if "_qcs_" in name:
            metric = row["metrics"]["bayes_error_val_selected"]
            qcs.append((regions, metric["mean"], metric["std"] or 0.0))
        else:
            qs.append((regions, row["metrics"]["bayes_error_ramsey_N64"]["mean"]))
    qcs.sort()
    qs.sort()

    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(
        [r for r, _ in qs], [e for _, e in qs], "ks-", label="QS Ramsey, exact Bayes"
    )
    ax.errorbar(
        [r for r, _, _ in qcs],
        [m for _, m, _ in qcs],
        yerr=[s for _, _, s in qcs],
        fmt="o-",
        capsize=3,
        label="QCS L = 64, S = 1 (this repo)",
    )
    if args.paper_fit:
        regions = np.arange(1, 7)
        ax.plot(
            regions,
            np.minimum(6.3 * (2 * regions - 1), 50),
            "k:",
            label="paper fit QS 6.3(2R-1)",
        )
        ax.plot(regions, 1.5 * (2 * regions - 1), "b:", label="paper fit QCS 1.5(2R-1)")
    ax.set_xlabel("Regions per class R")
    ax.set_ylabel("Classification error (%) at N = 64")
    ax.set_title(f"{args.name}\n{LABEL}", fontsize=8)
    ax.legend(fontsize=7)
    out = args.sweep_dir / f"{args.name}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    results = PAPER_DIR / "results"
    results.mkdir(exist_ok=True)
    shutil.copy(out, results / out.name)
    plt.close(fig)


if __name__ == "__main__":
    main()
