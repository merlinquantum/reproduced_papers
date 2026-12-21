"""Plot the Phase 5 reward-mechanism comparison from structured run artifacts.

Per-seed validity and recomputed NVU for each system, with mean markers.
Run directories are passed as CLI arguments (no hardcoded paths):

    python utils/plot_mechanism_comparison.py --output results/fig.png \
        "System A=outdir/run1,outdir/run2" "System B=outdir/run3,...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load(run_dir: str) -> dict:
    metrics = json.loads((Path(run_dir) / "metrics.json").read_text(encoding="utf-8"))
    config = json.loads(
        (Path(run_dir) / "config_snapshot.json").read_text(encoding="utf-8")
    )
    n = metrics.get("n_generated") or metrics.get("n_valid_molecules") or 0
    return {
        "seed": config["seed"],
        "val": metrics["validity_percent"],
        "nvu": metrics["uniqueness_percent"] * n / 100.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("systems", nargs="+", help="Label=run_dir1,run_dir2,...")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    labels, data = [], []
    for entry in args.systems:
        label, _, runs = entry.partition("=")
        labels.append(label)
        data.append(sorted((load(r) for r in runs.split(",")), key=lambda r: r["seed"]))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for ax, key, ylabel in (
        (axes[0], "val", "validity %"),
        (axes[1], "nvu", "NVU (distinct valid, recomputed)"),
    ):
        for i, runs in enumerate(data):
            xs = [i + (s["seed"] - 2) * 0.12 for s in runs]
            ax.scatter(
                xs,
                [s[key] for s in runs],
                s=28,
                alpha=0.75,
                label=f"seed {runs[0]['seed']}-{runs[-1]['seed']}" if i == 0 else None,
                color=f"C{i}",
            )
            mean = sum(s[key] for s in runs) / len(runs)
            ax.hlines(mean, i - 0.22, i + 0.22, color=f"C{i}", linewidth=2)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels([lbl.replace(" (", "\n(") for lbl in labels], fontsize=8)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_title("Validity per seed (mean bar)")
    axes[1].set_title("NVU per seed (mean bar)")
    fig.suptitle(
        "Phase 5 mechanism comparison: reward substrates, seeds 1/2/3, 50 epochs (partial, V2)",
        fontsize=10,
    )
    fig.savefig(args.output, dpi=160)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
