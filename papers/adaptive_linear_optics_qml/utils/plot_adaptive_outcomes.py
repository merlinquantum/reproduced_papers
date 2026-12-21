"""Figure for E5: adaptive outcomes (Eq. 16) and where photons are detected.

Usage (from the paper folder):

    python utils/plot_adaptive_outcomes.py \
        --adaptive-outcomes outdir/phase03/adaptive_outcomes/run_... \
        --results results

Panels (m = 8; n in {1, 2, 3, 4} as series):
(a) participation ratio 1 / sum_p Pr_adap[p]^2 (effective number of
    adaptive outcomes) versus k, against the count C(n+k, n) of Eq. 16;
(b) mean fraction r/n of input photons detected in the adaptive
    measurements versus k.
Saves ``adaptive_outcomes.png`` to the run directory and to ``results/``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from math import comb
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from plot_style import (
    SERIES_COLORS,
    SERIES_MARKERS,
    apply_style,
    load_metrics,
    save,
    scope_footer,
)

MODES = 8


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--adaptive-outcomes", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args(argv)
    apply_style()

    metrics = load_metrics(args.adaptive_outcomes)
    grouped: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for record in metrics["records"]:
        if record["m"] == MODES:
            grouped[(record["n"], record["k"])].append(record)
    photon_values = sorted({n for n, _ in grouped})
    k_values = sorted({k for _, k in grouped})

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for index, n_value in enumerate(photon_values):
        color, marker = SERIES_COLORS[index], SERIES_MARKERS[index]
        ratio = [
            np.mean([g["participation_ratio"] for g in grouped[(n_value, k)]])
            for k in k_values
        ]
        count = [comb(n_value + k, n_value) for k in k_values]
        axes[0].plot(
            k_values, ratio, color=color, marker=marker, label=f"n = {n_value}"
        )
        axes[0].plot(k_values, count, color=color, linestyle=":", linewidth=1.2)
        fraction = [
            np.mean([g["mean_detected_fraction"] for g in grouped[(n_value, k)]])
            for k in k_values
        ]
        axes[1].plot(
            k_values, fraction, color=color, marker=marker, label=f"n = {n_value}"
        )

    for ax in axes:
        ax.set_xticks(k_values)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("k, adaptive measurements")
    axes[0].set_ylabel("number of adaptive outcomes")
    axes[0].set_title(
        f"(a) Effective (solid) vs possible C(n+k, n) (dotted), m = {MODES}"
    )
    axes[0].legend(loc="upper left", fontsize=8)
    axes[1].set_ylim(0, 1)
    axes[1].set_xlabel("k, adaptive measurements")
    axes[1].set_ylabel("mean r / n")
    axes[1].set_title(f"(b) Fraction of photons detected adaptively, m = {MODES}")
    axes[1].legend(loc="upper left", fontsize=8)

    seeds = len({record["seed"] for record in metrics["records"]})
    scope_footer(figure, seeds)
    figure.tight_layout()
    save(figure, [args.adaptive_outcomes], args.results, "adaptive_outcomes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
