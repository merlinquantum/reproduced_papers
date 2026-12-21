"""Plot the Phase 5 fair comparison from ``phase5_comparison.json``.

Usage::

    python papers/QCS_quantum_sensing/utils/plot_phase5_comparison.py \
        --comparison papers/QCS_quantum_sensing/results/phase5_comparison.json

Panels: C2 error vs task complexity R (equal and unequal regions; C1 is the
unequal R = 6 point) for the QCS and both QS baselines; C3 and C4 bars for every
system with the paper's MLP read-out and with the Bayes-optimal count read-out,
plus the MerLin adaptation (hatched, MLP read-out). Error bars are the seed std.
Saves ``phase5_comparison.png`` next to the input file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LABEL = "partial RED-tier runs (reduced budget), simulated, 3 seeds; error bars = seed std; MerLin = photonic ADAPTATION"
PAPER = {"C3": {"QCS": 7.8, "QS": 35.5}, "C4": {"QCS": 6.6, "QS": 28.2}}


def _rows(result: dict, **match) -> list[dict]:
    return [row for row in result["rows"] if all(row[k] == v for k, v in match.items())]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--comparison", type=Path, required=True)
    args = parser.parse_args()
    result = json.loads(args.comparison.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    for ax, kind in zip(axes[0], ("equal", "unequal")):
        for system, style in (
            ("QCS L=64 S=1", "o-"),
            ("QS Ramsey (analytic)", "ks--"),
            ("QS trained L=1 S=64", "^:"),
        ):
            points = sorted(
                (int(row["group"].split("R=")[1]), row["mean"], row["std"] or 0.0)
                for row in _rows(result, claim="C2", system=system)
                if f" {kind} " in row["group"]
            )
            ax.errorbar(
                [p[0] for p in points],
                [p[1] for p in points],
                yerr=[p[2] for p in points],
                fmt=style,
                capsize=3,
                label=system,
            )
        ax.set_xlabel("Regions per class R")
        ax.set_ylabel("Exact Bayes error (%) at N = 64")
        title = f"C2: {kind} regions"
        ax.set_title(title + (" (C1 = R = 6)" if kind == "unequal" else ""), fontsize=9)
        ax.legend(fontsize=7)

    for ax, claim in zip(axes[1], ("C3", "C4")):
        names = [row["system"] for row in _rows(result, group=f"{claim} MLP read-out")]
        width = 0.38
        x = np.arange(len(names))
        for offset, group, color in (
            (-width / 2, f"{claim} MLP read-out", "tab:gray"),
            (width / 2, f"{claim} Bayes read-out", "tab:blue"),
        ):
            rows = {row["system"]: row for row in _rows(result, group=group)}
            ax.bar(
                x + offset,
                [rows[n]["mean"] for n in names],
                width,
                yerr=[rows[n]["std"] or 0.0 for n in names],
                capsize=3,
                color=color,
                label=group.split(" ", 1)[1],
            )
        merlin = _rows(result, group=f"{claim} MerLin adaptation")
        mx = len(names) + np.arange(len(merlin))
        ax.bar(
            mx,
            [row["mean"] for row in merlin],
            width,
            yerr=[row["std"] or 0.0 for row in merlin],
            capsize=3,
            color="tab:purple",
            hatch="//",
            label="MerLin adaptation (MLP)",
        )
        ax.axhline(PAPER[claim]["QCS"], color="r", ls="--", lw=1, label="paper QCS")
        ax.axhline(PAPER[claim]["QS"], color="k", ls="--", lw=1, label="paper QS")
        ax.set_xticks(
            list(x) + list(mx),
            names + [row["system"] for row in merlin],
            rotation=30,
            ha="right",
            fontsize=7,
        )
        ax.set_ylabel("Test error (%)")
        ax.set_title(
            f"{claim}: {'binary, N = 32' if claim == 'C3' else '4-class, N = 64'}",
            fontsize=9,
        )
        ax.legend(fontsize=6)
    fig.suptitle(
        f"Phase 5 fair comparison at equal sensing budget N\n{LABEL}", fontsize=8
    )
    fig.tight_layout()
    out = args.comparison.with_name("phase5_comparison.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
