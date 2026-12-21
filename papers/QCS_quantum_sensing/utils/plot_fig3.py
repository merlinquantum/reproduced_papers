"""Plot the Fig. 3 / Fig. 14 comparison: test error of each sensor at equal N.

Usage::

    python papers/QCS_quantum_sensing/utils/plot_fig3.py --sweep-dir <outdir/sweeps/e4e5_fig3_entangled_...>

Reads ``summary.json``; candidates are named ``<binary|4class>_<sensor>``. Bars show
the mean test error of the validation-selected top-k with the seed std; the
paper's QS and QCS values (binary N = 32: 35.5 % / 7.8 %; 4-class N = 64:
28.2 % / 6.6 %) are drawn as horizontal lines. Saves ``fig3_qcs_vs_qs.png`` in
the sweep directory and in ``results/``.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PAPER_DIR = Path(__file__).resolve().parents[1]
LABEL = "partial RED-tier run (3 restarts x 2 rounds x 40 epochs, 3 seeds)"
PAPER = {"binary": {"QS": 35.5, "QCS": 7.8}, "4class": {"QS": 28.2, "QCS": 6.6}}
TITLES = {"binary": "Binary Logspirals, N = 32", "4class": "4-class Logspirals, N = 64"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sweep-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((args.sweep_dir / "summary.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, task in zip(axes, ("binary", "4class")):
        rows = [
            (name.removeprefix(f"{task}_"), row["metrics"]["test_error_val_selected"])
            for name, row in summary["candidates"].items()
            if name.startswith(f"{task}_")
        ]
        names = [name for name, _ in rows]
        ax.bar(
            range(len(rows)),
            [m["mean"] for _, m in rows],
            yerr=[m["std"] or 0.0 for _, m in rows],
            capsize=3,
            color=["tab:blue" if n.startswith("qcs") else "tab:gray" for n in names],
        )
        ax.axhline(PAPER[task]["QS"], color="k", ls="--", label="paper QS")
        ax.axhline(PAPER[task]["QCS"], color="r", ls="--", label="paper QCS")
        ax.set_xticks(range(len(rows)), names, rotation=35, ha="right", fontsize=7)
        ax.set_ylabel("Test error (%)")
        ax.set_title(TITLES[task], fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle(f"Fig. 3 / Fig. 14 reproduction: {LABEL}", fontsize=8)
    out = args.sweep_dir / "fig3_qcs_vs_qs.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    results = PAPER_DIR / "results"
    results.mkdir(exist_ok=True)
    shutil.copy(out, results / out.name)
    plt.close(fig)


if __name__ == "__main__":
    main()
