#!/usr/bin/env python3
"""Plot theta and accuracy trajectories of one run, in the style of Figs. 3-4.

Usage, from the paper folder::

    python utils/plot_trajectories.py outdir/run_YYYYMMDD-HHMMSS results/fig3.png \
        --label paper-accurate --fold mod_pi

The figure is written to the given path and, under the same file name, to the
run directory.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from lib.metrics import rolling_mean  # noqa: E402

logger = logging.getLogger(__name__)


def fold_theta(theta: np.ndarray, fold: str) -> np.ndarray:
    """Fold angles modulo pi, as the paper's figures do.

    Parameters
    ----------
    theta : numpy.ndarray
        Angles in radians.
    fold : str
        ``"centered"`` folds into ``(-pi/2, pi/2]`` (Fig. 4); ``"mod_pi"`` folds
        into ``[0, pi)`` (Fig. 3, where the optimum ``pi/2`` must not sit on the
        wrapping boundary).

    Returns
    -------
    numpy.ndarray
        Folded angles.
    """
    if fold == "mod_pi":
        return theta % math.pi
    if fold == "centered":
        return -((-theta + math.pi / 2) % math.pi - math.pi / 2)
    raise ValueError(f"Unknown fold {fold!r}")


def plot_run(
    run_dir: Path,
    figure_path: Path,
    rolling_window: int,
    label: str,
    fold: str,
    variants: list[str] | None,
) -> None:
    """Write one figure with a column per variant.

    Parameters
    ----------
    run_dir : pathlib.Path
        Run directory holding ``metrics.json`` and ``trajectories.npz``.
    figure_path : pathlib.Path
        Output image path.
    rolling_window : int
        Window of the rolling training accuracy.
    label : str
        Result-scope label printed in the title (for example ``paper-accurate``).
    fold : str
        Folding of theta, see ``fold_theta``.
    variants : list[str] | None
        Variants to draw, in column order. ``None`` draws every variant of the
        run in config order.
    """
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    if variants is None:
        config_snapshot = json.loads(
            (run_dir / "config_snapshot.json").read_text(encoding="utf-8")
        )
        variant_names = [variant["name"] for variant in config_snapshot["variants"]]
    else:
        variant_names = variants
    with np.load(run_dir / metrics["trajectories_path"]) as trajectories:
        figure, axes = plt.subplots(
            2,
            len(variant_names),
            figsize=(5 * len(variant_names), 6),
            sharex="col",
            squeeze=False,
        )
        for column, variant in enumerate(variant_names):
            theta_axis, accuracy_axis = axes[0, column], axes[1, column]
            for seed in metrics["seeds"]:
                prefix = f"{variant}/seed_{seed}"
                theta = trajectories[f"{prefix}/theta"]
                steps = np.arange(1, len(theta) + 1)
                theta_axis.plot(steps, fold_theta(theta, fold), alpha=0.6, linewidth=1)
                if f"{prefix}/correct" in trajectories:
                    accuracy_axis.plot(
                        steps,
                        rolling_mean(trajectories[f"{prefix}/correct"], rolling_window),
                        alpha=0.6,
                        linewidth=1,
                    )
                if f"{prefix}/test_accuracy" in trajectories:
                    accuracy_axis.plot(
                        trajectories[f"{prefix}/evaluation_steps"],
                        trajectories[f"{prefix}/test_accuracy"],
                        alpha=0.6,
                        linewidth=1,
                        linestyle="--",
                    )
            first_seed = metrics["seeds"][0]
            structure = trajectories[f"{variant}/seed_{first_seed}/structure"]
            theta_axis.plot(
                np.arange(1, len(structure) + 1),
                fold_theta(structure, fold),
                color="black",
                linewidth=1.5,
                label="optimal theta",
            )
            theta_axis.set_title(variant)
            theta_axis.set_ylabel(
                "theta mod pi" if fold == "mod_pi" else "theta folded to (-pi/2, pi/2]"
            )
            theta_axis.legend()
            accuracy_axis.set_ylabel(
                f"accuracy (solid: rolling {rolling_window} train, dashed: test)"
            )
            accuracy_axis.set_xlabel("iteration")
            accuracy_axis.set_ylim(0, 1.05)
    figure.suptitle(
        f"{metrics['experiment']}: {label}; one line per seed "
        f"({len(metrics['seeds'])} seeds)"
    )
    figure.tight_layout()
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_path, dpi=150)
    figure.savefig(run_dir / figure_path.name, dpi=150)
    plt.close(figure)
    logger.info("FIGURE_WRITTEN | path=%s", figure_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("figure_path", type=Path)
    parser.add_argument("--rolling-window", type=int, default=50)
    parser.add_argument("--label", required=True)
    parser.add_argument("--fold", choices=("centered", "mod_pi"), default="centered")
    parser.add_argument("--variants", nargs="+", default=None)
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    plot_run(
        arguments.run_dir,
        arguments.figure_path,
        arguments.rolling_window,
        arguments.label,
        arguments.fold,
        arguments.variants,
    )


if __name__ == "__main__":
    main()
