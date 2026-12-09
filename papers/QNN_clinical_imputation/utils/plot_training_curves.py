"""Training-error curves per network method (layout of the paper's Fig. 7).

Reads ``training_curves.json`` of every completed run of a planned sweep
(one or more sweep directories; paths taken from ``sweep_status.json``), averages the per-epoch training MSE over seeds and
folds and plots one curve per method. The error is converted to the original
units of the target feature with the stored target standard deviation.
Writes the figure and the plotted numbers into the first sweep directory and
into ``--results-dir``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def collect_curves(sweep_dirs: list[Path]) -> dict[str, np.ndarray]:
    """Return per method an array ``(n_curves, n_epochs)`` of training MSE.

    Parameters
    ----------
    sweep_dirs : list[pathlib.Path]
        Sweep directories with ``sweep_status.json`` (all attempts of one
        planned sweep; only ``COMPLETED`` runs are read).

    Returns
    -------
    dict[str, numpy.ndarray]
        Training MSE in original units, one row per seed and fold.
    """
    curves: dict[str, list[list[float]]] = {}
    for sweep_dir in sweep_dirs:
        status = json.loads(
            (sweep_dir / "sweep_status.json").read_text(encoding="utf-8")
        )
        for run in status["runs"]:
            if run["status"] != "COMPLETED":
                continue
            path = sweep_dir / run["run_dir"] / "training_curves.json"
            for fold_curves in json.loads(path.read_text(encoding="utf-8")).values():
                for method, report in fold_curves.items():
                    scale = report["target_std"] ** 2
                    curves.setdefault(method, []).append(
                        [record["train_mse"] * scale for record in report["history"]]
                    )
    return {method: np.asarray(rows) for method, rows in curves.items()}


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep_dirs", nargs="+", type=Path)
    parser.add_argument("--title", required=True)
    parser.add_argument("--scope-label", required=True)
    parser.add_argument("--name", required=True, help="output file stem")
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()

    curves = collect_curves(args.sweep_dirs)
    figure, axis = plt.subplots(figsize=(7, 4.5))
    table = {}
    for method, values in curves.items():
        mean = values.mean(axis=0)
        epochs = np.arange(1, len(mean) + 1)
        axis.plot(epochs, mean, label=f"{method} (n={values.shape[0]})")
        table[method] = {
            "n_curves": int(values.shape[0]),
            "mean_train_mse_per_epoch": mean.tolist(),
            "final_mean": float(mean[-1]),
            "final_std": float(values[:, -1].std(ddof=1))
            if values.shape[0] > 1
            else None,
        }
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Training MSE of the target feature (original units)")
    axis.set_yscale("log")
    axis.set_title(f"{args.title}\n{args.scope_label}", fontsize=10)
    axis.legend(fontsize=8)
    axis.grid(alpha=0.3)
    figure.tight_layout()
    for folder in (args.sweep_dirs[0], args.results_dir):
        folder.mkdir(parents=True, exist_ok=True)
        figure.savefig(folder / f"{args.name}.png", dpi=150)
        (folder / f"{args.name}.json").write_text(
            json.dumps(table, indent=2) + "\n", encoding="utf-8"
        )
    plt.close(figure)


if __name__ == "__main__":
    main()
