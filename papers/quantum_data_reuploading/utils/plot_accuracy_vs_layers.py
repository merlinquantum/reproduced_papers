"""Plot test accuracy versus the number of layers from sweep summaries.

Reads ``summary.json`` of each given sweep; no run directory is hard-coded. For
every sweep it draws the mean ± sample standard deviation over seeds under two
epoch-selection rules, the per-seed values, and the paper's single-run values.
Figures are saved to the sweep directory and to ``results/``.

Usage
-----
``python utils/plot_accuracy_vs_layers.py --sweep-dir <SWEEP_DIR> [--sweep-dir
...]``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parents[1]
RULE_STYLE = {
    "final_epoch": ("final epoch", "tab:blue", "o"),
    "best_validation": ("best validation (primary)", "tab:green", "s"),
}


def plot_sweep(summary: dict, destinations: list[Path]) -> None:
    """Draw accuracy against layers for one classification sweep.

    Parameters
    ----------
    summary : dict
        Parsed ``summary.json`` of a classification sweep.
    destinations : list of pathlib.Path
        Files the figure is written to.
    """
    candidates = summary["candidates"]
    layers = [record["layers"] for record in candidates.values()]
    figure, axis = plt.subplots(figsize=(6.2, 4.2))
    for offset, (rule, (label, color, marker)) in zip(
        (-0.05, 0.05), RULE_STYLE.items()
    ):
        means = [
            record[rule]["test_accuracy"]["mean"] for record in candidates.values()
        ]
        stds = [
            record[rule]["test_accuracy"]["std"] or 0.0
            for record in candidates.values()
        ]
        axis.errorbar(
            [x + offset for x in layers],
            means,
            yerr=stds,
            color=color,
            marker=marker,
            capsize=3,
            label=f"this reproduction, {label}",
        )
        for x, record in zip(layers, candidates.values()):
            axis.scatter(
                [x + offset] * len(record[rule]["test_accuracy"]["values"]),
                record[rule]["test_accuracy"]["values"],
                color=color,
                alpha=0.25,
                s=12,
            )
    paper = {
        record["layers"]: record["paper_test_accuracy"]
        for record in candidates.values()
        if record["paper_test_accuracy"] is not None
    }
    if paper:
        axis.scatter(
            list(paper),
            list(paper.values()),
            marker="*",
            s=130,
            color="tab:red",
            zorder=5,
            label="paper (single run)",
        )
    axis.axhline(0.5, color="gray", linestyle=":", linewidth=1)
    axis.set_xticks(layers)
    axis.set_xlabel("re-uploading layers L (= input copies)")
    axis.set_ylabel("test accuracy")
    axis.set_ylim(0.4, 1.02)
    seeds = next(iter(candidates.values()))["successful_runs"]
    axis.set_title(
        f"{summary['plan_name']}\n"
        f"paper-setting hyperparameters, synthetic data, {seeds} seeds, "
        f"{summary['coverage'].lower()}",
        fontsize=9,
    )
    axis.legend(fontsize=7, loc="lower right")
    figure.tight_layout()
    for destination in destinations:
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=150)
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    """Plot every given sweep.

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
    parser.add_argument("--sweep-dir", type=Path, action="append", required=True)
    args = parser.parse_args(argv)
    for sweep_dir in args.sweep_dir:
        summary = json.loads((sweep_dir / "summary.json").read_text(encoding="utf-8"))
        name = f"accuracy_vs_layers_{summary['plan_name']}.png"
        plot_sweep(summary, [sweep_dir / name, PROJECT_DIR / "results" / name])
        print(f"wrote {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
