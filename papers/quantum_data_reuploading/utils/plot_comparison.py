"""Plot the Phase 5 comparison from ``results/comparison_summary.json``.

One panel per task: validation-selected test accuracy against the number of layers for the
reproduced gate model, the parameter-matched classical control and (where it ran) the
MerLin adaptation, with the paper's single-run values as stars. The title states that the
classical control is an oracle-feature context and that nothing here is an advantage test.

Usage
-----
``python utils/plot_comparison.py [--summary <comparison_summary.json>]``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parents[1]
STYLE = {
    "gate": ("re-uploading gate model", "tab:blue", "o", -0.06),
    "classical": (
        "classical net, exact features (oracle context)",
        "tab:red",
        "^",
        0.0,
    ),
    "merlin": ("MerLin dual-rail adaptation (reduced scope)", "tab:orange", "s", 0.06),
}


def main(argv: list[str] | None = None) -> int:
    """Draw the comparison figure.

    Parameters
    ----------
    argv : list of str | None
        Command-line arguments. Default value is None, which reads ``sys.argv``.

    Returns
    -------
    int
        Zero on success.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--summary",
        type=Path,
        default=PROJECT_DIR / "results" / "comparison_summary.json",
    )
    args = parser.parse_args(argv)
    records = json.loads(args.summary.read_text(encoding="utf-8"))["records"]

    figure, axes = plt.subplots(
        1, len(records), figsize=(4.3 * len(records), 4.0), sharey=True
    )
    for axis, (task, items) in zip(axes, records.items()):
        for system, (label, color, marker, shift) in STYLE.items():
            points = sorted(
                (r["layers"], *r["best_validation"])
                for r in items
                if r["system"] == system
            )
            if not points:
                continue
            axis.errorbar(
                [p[0] + shift for p in points],
                [p[1] for p in points],
                yerr=[p[2] for p in points],
                color=color,
                marker=marker,
                capsize=3,
                label=label,
            )
        paper = {
            r["layers"]: r["paper_value"] for r in items if r["paper_value"] is not None
        }
        if paper:
            axis.scatter(
                list(paper),
                list(paper.values()),
                marker="*",
                s=120,
                color="black",
                zorder=5,
                label="paper (single run)",
            )
        axis.axhline(0.5, color="gray", linestyle=":", linewidth=1)
        axis.set_title(task, fontsize=9)
        axis.set_xlabel("layers L")
        axis.set_xticks(sorted({r["layers"] for r in items}))
        axis.set_ylim(0.4, 1.02)
    axes[0].set_ylabel("test accuracy (best-validation epoch)")
    axes[-1].legend(fontsize=6, loc="lower right")
    figure.suptitle(
        "Comparison context, not an advantage test: the classical net sees the exact state "
        "description; paper-setting protocol, synthetic data, 5 seeds",
        fontsize=8,
    )
    figure.tight_layout()
    destination = PROJECT_DIR / "results" / "comparison_accuracy_vs_layers.png"
    destination.parent.mkdir(exist_ok=True)
    figure.savefig(destination, dpi=150)
    plt.close(figure)
    print(f"wrote {destination.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
