"""Plot prediction histograms of a sweep, in the style of the paper's Figs. 7, 8, 10.

For the seed given by ``--seed`` and every depth of a classification sweep, the
test inputs are binned by the quantity the label is derived from (purity,
entanglement entropy or ``r_z``) and colored by the predicted class, read from
each run's ``predictions.npz``. Figures go to the sweep directory and to
``results/``.

Usage
-----
``python utils/plot_histograms.py --sweep-dir <SWEEP_DIR> --seed 0``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parents[1]
X_LABELS = {
    "purity": "purity",
    "entanglement_entropy": "Renyi-2 entanglement entropy (bits)",
    "bloch_abs_z": "$r_z$",
    "bloch_upper_middle_lower": "$r_z$",
}


def main(argv: list[str] | None = None) -> int:
    """Draw one histogram panel per depth for one seed.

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
    parser.add_argument("--sweep-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args(argv)

    sweep_dir = args.sweep_dir.resolve()
    status = json.loads((sweep_dir / "sweep_status.json").read_text(encoding="utf-8"))
    runs = [
        run
        for run in status["runs"]
        if run["seed"] == args.seed and run["status"] == "COMPLETED"
    ]
    if not runs:
        raise SystemExit(f"No completed run with seed {args.seed} in {sweep_dir}.")
    figure, axes = plt.subplots(
        1, len(runs), figsize=(3.2 * len(runs), 3.0), sharey=True
    )
    axes = np.atleast_1d(axes)
    task = None
    for axis, run in zip(axes, runs):
        run_dir = sweep_dir / run["run_dir"]
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        task = metrics["task"]
        data = np.load(run_dir / "predictions.npz")
        predicted_one = data["test_outputs"] >= float(data["output_threshold"])
        metric = data["test_metric"]
        edges = np.linspace(metric.min(), metric.max(), 21)
        axis.hist(
            [metric[predicted_one], metric[~predicted_one]],
            bins=edges,
            stacked=True,
            color=["tab:blue", "tab:red"],
            label=["predicted 1", "predicted 0"],
        )
        accuracy = metrics["selection_rules"]["final_epoch"]["test_accuracy"]
        axis.set_title(
            f"L = {metrics['model']['layers']}  (acc {accuracy:.2f})", fontsize=9
        )
        axis.set_xlabel(X_LABELS[task], fontsize=8)
    axes[0].set_ylabel("test samples")
    axes[-1].legend(fontsize=7)
    figure.suptitle(
        f"{task}, seed {args.seed}, final-epoch predictions "
        "(paper-setting hyperparameters, synthetic data, single seed shown)",
        fontsize=8,
    )
    figure.tight_layout()
    name = f"histograms_{task}_seed{args.seed}.png"
    for destination in (sweep_dir / name, PROJECT_DIR / "results" / name):
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=150)
    plt.close(figure)
    print(f"wrote {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
