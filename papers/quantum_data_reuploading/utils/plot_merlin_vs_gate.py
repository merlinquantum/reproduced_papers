"""Plot the MerLin dual-rail adaptation against the gate model.

Each panel is one Bloch-sphere rule: final-epoch test accuracy against the number of
layers for the gate model and for the adaptation (mean ± sample standard deviation over
seeds, with the per-seed values), plus optional 5000-epoch diagnostic points. Figures go
to the MerLin sweep directory of the first panel's rule and to ``results/``.

Usage
-----
``python utils/plot_merlin_vs_gate.py --panel <TITLE> <MERLIN_SWEEP_DIR> <GATE_SWEEP_DIR>
[--panel ...] [--diagnostic <TITLE> <LABEL> <L> <SWEEP_DIR> ...]``
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parents[1]


def _series(sweep_dir: Path) -> dict[int, list[float]]:
    status = json.loads((sweep_dir / "sweep_status.json").read_text(encoding="utf-8"))
    series: dict[int, list[float]] = {}
    for run in status["runs"]:
        if run["status"] != "COMPLETED":
            continue
        metrics = json.loads(
            (sweep_dir / run["metrics_path"]).read_text(encoding="utf-8")
        )
        series.setdefault(metrics["model"]["layers"], []).append(
            metrics["curves"]["test_accuracy"][-1]
        )
    return series


def main(argv: list[str] | None = None) -> int:
    """Draw one panel per rule and save the figure.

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
        "--panel",
        nargs=3,
        action="append",
        required=True,
        metavar=("TITLE", "MERLIN_SWEEP_DIR", "GATE_SWEEP_DIR"),
    )
    parser.add_argument(
        "--diagnostic",
        nargs=4,
        action="append",
        default=[],
        metavar=("TITLE", "LABEL", "L", "SWEEP_DIR"),
    )
    args = parser.parse_args(argv)

    figure, axes = plt.subplots(
        1, len(args.panel), figsize=(5.6 * len(args.panel), 4.2), sharey=True
    )
    axes = [axes] if len(args.panel) == 1 else list(axes)
    for axis, (title, merlin_dir, gate_dir) in zip(axes, args.panel):
        for label, directory, color, marker, shift in (
            ("gate model (SU(4) layers)", gate_dir, "tab:blue", "o", -0.04),
            (
                "MerLin dual-rail adaptation, 1000 epochs",
                merlin_dir,
                "tab:orange",
                "s",
                0.04,
            ),
        ):
            series = _series(Path(directory))
            depths = sorted(series)
            axis.errorbar(
                [d + shift for d in depths],
                [statistics.fmean(series[d]) for d in depths],
                yerr=[statistics.stdev(series[d]) for d in depths],
                color=color,
                marker=marker,
                capsize=3,
                label=label,
            )
            for depth in depths:
                axis.scatter(
                    [depth + shift] * len(series[depth]),
                    series[depth],
                    color=color,
                    alpha=0.25,
                    s=12,
                )
        for diag_title, _label, depth, directory in args.diagnostic:
            if diag_title != title:
                continue
            values = [
                v
                for layers, vs in _series(Path(directory)).items()
                if layers == int(depth)
                for v in vs
            ]
            axis.errorbar(
                [int(depth) + 0.12],
                [statistics.fmean(values)],
                yerr=[statistics.stdev(values)],
                color="tab:green",
                marker="D",
                capsize=3,
                label="MerLin adaptation, 5000 epochs (diagnostic)",
            )
            axis.scatter(
                [int(depth) + 0.12] * len(values),
                values,
                color="tab:green",
                alpha=0.25,
                s=12,
            )
        axis.axhline(0.5, color="gray", linestyle=":", linewidth=1)
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("layers L (= copies = photons - 1)")
        axis.set_xticks([1, 2, 3])
        axis.set_ylim(0.4, 1.02)
    axes[0].set_ylabel("final-epoch test accuracy")
    axes[-1].legend(fontsize=7, loc="lower right")
    figure.suptitle(
        "Photonic ADAPTATION (reduced scope: pure single-qubit inputs, exact simulation) vs gate "
        "model; paper-setting hyperparameters, synthetic data, 5 seeds",
        fontsize=8,
    )
    figure.tight_layout()
    name = "merlin_vs_gate_bloch.png"
    for destination in (Path(args.panel[0][1]) / name, PROJECT_DIR / "results" / name):
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=150)
    plt.close(figure)
    print(f"wrote {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
