"""Figure for E6/E7: convergence of the sampling estimators.

Usage (from the paper folder):

    python utils/plot_estimators.py \
        --algorithm1 outdir/phase03/algorithm1_shots/run_... \
        --gurvits outdir/phase03/gurvits/run_... \
        --results results

Panels:
(a, b) Algorithm 1 mean abs error versus T for the two-device and
       single-device forms. Each panel measures the error against the
       estimator's own expectation and against the normalised overlap
       (Eq. 39), with a T^(-1/2) guide line.
(c)    Gurvits estimator mean abs error versus number of samples N for
       row-repeated U_{s,t}, with n in {4, 6, 8}.
Saves ``estimators.png`` to both run directories and to ``results/``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from plot_style import (
    SERIES_COLORS,
    SERIES_MARKERS,
    TEXT_SECONDARY,
    apply_style,
    load_metrics,
    save,
    scope_footer,
)

FORM_TITLES = {
    "two_device": "(a) Algorithm 1, two interferometers (kernel use)",
    "single_device": "(b) Algorithm 1 as printed, one interferometer",
}


def _guide(ax, x_values: np.ndarray, anchor: float) -> None:
    ax.plot(
        x_values,
        anchor * (x_values / x_values[0]) ** -0.5,
        color=TEXT_SECONDARY,
        linestyle=":",
        linewidth=1.2,
        label="slope -1/2 guide",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--algorithm1", type=Path, required=True)
    parser.add_argument("--gurvits", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args(argv)
    apply_style()

    algorithm1 = load_metrics(args.algorithm1)
    gurvits = load_metrics(args.gurvits)
    shots = np.array(algorithm1["summary"]["shots"], dtype=float)
    keys = [str(int(value)) for value in shots]

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, form in zip(axes[:2], ("two_device", "single_device"), strict=True):
        records = [record for record in algorithm1["records"] if record["form"] == form]
        own = np.array(
            [
                [r["mean_abs_error_vs_algorithm_expectation"][key] for key in keys]
                for r in records
            ]
        ).mean(0)
        target = np.array(
            [
                [r["mean_abs_error_vs_normalised_overlap"][key] for key in keys]
                for r in records
            ]
        ).mean(0)
        ax.plot(
            shots,
            own,
            color=SERIES_COLORS[0],
            marker=SERIES_MARKERS[0],
            label="vs its own expectation",
        )
        ax.plot(
            shots,
            target,
            color=SERIES_COLORS[1],
            marker=SERIES_MARKERS[1],
            linestyle="--",
            label="vs normalised overlap (Eq. 39)",
        )
        _guide(ax, shots, own[0])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("T, post-selected runs")
        ax.set_ylabel("mean abs error")
        ax.set_title(f"{FORM_TITLES[form]}\n{len(records)} instances")
        ax.legend(loc="lower left", fontsize=8)

    ax = axes[2]
    grouped: dict[int, list[dict]] = defaultdict(list)
    for record in gurvits["records"]:
        if record["kind"] == "repeated_rows":
            grouped[record["size"]].append(record)
    samples = None
    for index, size in enumerate(sorted(grouped)):
        group = grouped[size]
        sample_keys = list(group[0]["mean_abs_error"])
        samples = np.array([int(key) for key in sample_keys], dtype=float)
        errors = np.array(
            [[g["mean_abs_error"][key] for key in sample_keys] for g in group]
        ).mean(0)
        ax.plot(
            samples,
            errors,
            color=SERIES_COLORS[index],
            marker=SERIES_MARKERS[index],
            label=f"n = {size}",
        )
    _guide(ax, samples, ax.lines[0].get_ydata()[0])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("N, Gurvits samples")
    ax.set_ylabel("mean abs error of Per(U_{s,t})")
    ax.set_title("(c) Gurvits estimator (Lemma 2)\nrow-repeated U_{s,t}, m = 16")
    ax.legend(loc="lower left", fontsize=8)

    seeds_algorithm1 = len({record["seed"] for record in algorithm1["records"]})
    seeds_gurvits = len({record["seed"] for record in gurvits["records"]})
    scope_footer(
        figure, f"{seeds_algorithm1} seeds in (a, b), {seeds_gurvits} seeds in (c)"
    )
    figure.tight_layout()
    save(figure, [args.algorithm1, args.gurvits], args.results, "estimators")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
