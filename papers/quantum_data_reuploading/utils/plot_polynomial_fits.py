"""Plot the polynomial-fitting results (Fig. 5) from structured artifacts.

Top row: for each target of a ``polynomial_fitting`` sweep, the target and the
fitted curve of the chosen seed (final-epoch predictions from each run's
``predictions.npz``). Bottom row: the maximum error of the untrained Eq. (27)
circuit against the rotation scale ``Delta``, read from a ``theory_checks`` run's
``metrics.json``. Figures go to the sweep directory and to ``results/``.

Usage
-----
``python utils/plot_polynomial_fits.py --sweep-dir <SWEEP_DIR> --theory-run
<THEORY_RUN_DIR> --seed 0``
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


def main(argv: list[str] | None = None) -> int:
    """Draw the trained fits and the Eq. (27) error curves.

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
    parser.add_argument("--theory-run", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args(argv)

    sweep_dir = args.sweep_dir.resolve()
    status = json.loads((sweep_dir / "sweep_status.json").read_text(encoding="utf-8"))
    runs = [
        run
        for run in status["runs"]
        if run["seed"] == args.seed and run["status"] == "COMPLETED"
    ]
    theory = json.loads(
        (args.theory_run.resolve() / "metrics.json").read_text(encoding="utf-8")
    )
    figure, axes = plt.subplots(2, max(len(runs), len(theory["eq27"])), figsize=(10, 6))
    for axis, run in zip(axes[0], runs):
        run_dir = sweep_dir / run["run_dir"]
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        data = np.load(run_dir / "predictions.npz")
        axis.plot(data["lambdas"], data["targets"], color="tab:green", label="target")
        axis.plot(
            data["lambdas"],
            data["final_predictions"],
            color="tab:blue",
            linestyle="--",
            label="fit (final epoch)",
        )
        axis.set_title(
            f"{metrics['target']}, L = {metrics['model']['layers']}, "
            f"MSE {metrics['final_mse']:.1e}",
            fontsize=9,
        )
        axis.set_xlabel(r"$\lambda$")
        axis.legend(fontsize=7)
    for axis in axes[0][len(runs) :]:
        axis.axis("off")
    for axis, (name, case) in zip(axes[1], theory["eq27"].items()):
        axis.loglog(case["deltas"], case["max_abs_error"], "o-", color="tab:purple")
        axis.set_title(f"Eq. (27), target {name}", fontsize=9)
        axis.set_xlabel(r"rotation scale $\Delta$")
        axis.set_ylabel("max |circuit - polynomial|")
    for axis in axes[1][len(theory["eq27"]) :]:
        axis.axis("off")
    figure.suptitle(
        f"Polynomial fitting, seed {args.seed}: trained restricted circuit (top, 10000 "
        "epochs, synthetic data) and untrained Eq. (27) circuit (bottom, exact)",
        fontsize=9,
    )
    figure.tight_layout()
    name = f"polynomial_fits_seed{args.seed}.png"
    for destination in (sweep_dir / name, PROJECT_DIR / "results" / name):
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(destination, dpi=150)
    plt.close(figure)
    print(f"wrote {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
