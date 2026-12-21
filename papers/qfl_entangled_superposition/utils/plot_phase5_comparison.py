"""Plot the Phase 5 comparison from the JSON written by ``compare_classical.py``.

Usage::

    python utils/plot_phase5_comparison.py results/phase5_comparison.json results/fig_phase5_comparison.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ALPHAS = ("0.1", "1", "10")
# (system label in the JSON, provenance substring, legend label, colour, hatch)
SERIES = (
    ("eSQFL", "S2b", "eSQFL (gate, lr 0.2)", "#2a6fbb", ""),
    ("Vanilla QFL", "S2b", "Vanilla QFL (gate, lr 0.2)", "#e08a2c", ""),
    ("Vanilla SQNN", "S2b", "Vanilla SQNN (gate, lr 0.2)", "#8c8c8c", ""),
    ("Classical ring_residual", "P5-M", "Classical control (lr 0.2)", "#3a9a5b", ""),
    ("MerLin esqfl", "merlin_tuning", "MerLin eSQFL (adaptation)", "#2a6fbb", "//"),
    (
        "MerLin vanilla_qfl",
        "merlin_tuning",
        "MerLin Vanilla QFL (adaptation)",
        "#e08a2c",
        "//",
    ),
)


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = Path(sys.argv[2])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0), sharey=True)
    width = 0.8 / len(SERIES)
    for axis, depth in zip(axes, ("L1", "L3"), strict=True):
        for index, (system, provenance, label, colour, hatch) in enumerate(SERIES):
            xs, means, stds = [], [], []
            for position, alpha in enumerate(ALPHAS):
                rows = [
                    r
                    for r in data["systems"]
                    if r["system"] == system
                    and provenance in r["provenance"]
                    and r["setting"].startswith(f"alpha {alpha},")
                ]
                if not rows:
                    continue
                xs.append(position + (index - len(SERIES) / 2 + 0.5) * width)
                means.append(rows[0][f"test_acc_{depth}"])
                stds.append(rows[0][f"test_acc_{depth}_std"])
            axis.bar(
                xs,
                means,
                width,
                yerr=stds,
                capsize=2,
                color=colour,
                hatch=hatch,
                edgecolor="white" if not hatch else "black",
                label=label,
            )
        if depth == "L3":
            for paper in data["paper_reported"]:
                for position, alpha in enumerate(ALPHAS):
                    if paper["setting"] == f"alpha {alpha}, 17 dB":
                        axis.plot(
                            position,
                            paper["value"],
                            "k*",
                            markersize=11,
                            label="paper-reported eSQFL (single run)"
                            if alpha == "0.1"
                            else None,
                        )
        axis.set_xticks(range(len(ALPHAS)), [f"alpha {a}" for a in ALPHAS])
        axis.set_title(f"Test accuracy, depth {depth} (17 dB)")
        axis.axhline(0.25, color="k", lw=0.6, ls=":")
        axis.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("top-1 accuracy (mean +- std, 5 seeds)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, loc="lower center", ncol=4)
    fig.suptitle(
        "Phase 5: 36-parameter models, same data/channel/rounds, lr selected on validation "
        "[preliminary, 5 seeds; MerLin = simulated adaptation, alpha 10 only]",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"written {out}")


if __name__ == "__main__":
    main()
