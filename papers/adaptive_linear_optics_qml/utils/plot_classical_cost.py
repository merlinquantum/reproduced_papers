"""Figure for E4a/E4b: cost of the paper's classical algorithms (Tables 2-4).

Usage (from the paper folder):

    python utils/plot_classical_cost.py \
        --scaling-probability outdir/phase03/scaling_probability/run_... \
        --scaling-overlap outdir/phase03/scaling_overlap/run_... \
        --results results

Three panels:
(a) Eq. 28 median time over (k, r), with the term counts C(k+r-1, r)
    annotated (Table 2);
(b) Lemma 1 median time versus r for n in {6, 8, 10, 12}, peaking at
    r = n/2 (Tables 3-4);
(c) Lemma 1 and Eq. 34 median time versus k at fixed (m, n, r) = (16, 8, 4),
    showing that Lemma 1 has no explicit k dependence.
Saves ``classical_cost.png`` to both run directories and to ``results/``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from plot_style import (
    SEQUENTIAL_CMAP,
    SERIES_COLORS,
    SERIES_MARKERS,
    TEXT_PRIMARY,
    apply_style,
    load_metrics,
    save,
    scope_footer,
)

PHOTON_SERIES = (6, 8, 10, 12)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scaling-probability", type=Path, required=True)
    parser.add_argument("--scaling-overlap", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args(argv)
    apply_style()

    probability = load_metrics(args.scaling_probability)
    overlap = load_metrics(args.scaling_overlap)

    grouped: dict[tuple[int, int], list[float]] = defaultdict(list)
    terms: dict[tuple[int, int], int] = {}
    for record in probability["records"]:
        grouped[(record["k"], record["r"])].append(record["seconds"])
        terms[(record["k"], record["r"])] = record["terms"]
    k_values = sorted({k for k, _ in grouped})
    r_values = sorted({r for _, r in grouped})
    grid = np.array(
        [[np.median(grouped[(k, r)]) * 1e3 for r in r_values] for k in k_values]
    )

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    ax = axes[0]
    image = ax.imshow(
        np.log10(grid),
        origin="lower",
        cmap=SEQUENTIAL_CMAP,
        aspect="auto",
        extent=(
            r_values[0] - 0.5,
            r_values[-1] + 0.5,
            k_values[0] - 0.5,
            k_values[-1] + 0.5,
        ),
    )
    for k in k_values:
        for r in r_values:
            value = terms[(k, r)]
            shade = np.log10(grid[k_values.index(k), r_values.index(r)])
            dark_cell = shade > np.log10(grid).mean()
            ax.text(
                r,
                k,
                str(value),
                ha="center",
                va="center",
                fontsize=6.5,
                color="white" if dark_cell else TEXT_PRIMARY,
            )
    ax.grid(False)
    ax.set_xlabel("r, photons detected in the adaptive measurements")
    ax.set_ylabel("k, adaptive measurements")
    m, n = probability["records"][0]["m"], probability["records"][0]["n"]
    ax.set_title(f"(a) Eq. 28 probability, m={m}, n={n}\ncell text: terms C(k+r-1, r)")
    colorbar = figure.colorbar(image, ax=ax, fraction=0.046)
    colorbar.set_label("log10 median time (ms)")

    photon: dict[tuple[int, int], list[float]] = defaultdict(list)
    adaptive: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    adaptive_point = None
    for record in overlap["records"]:
        if record["sweep"] == "photon_sweep":
            photon[(record["n"], record["r"])].append(record["lemma1_seconds"])
        else:
            adaptive[record["k"]]["lemma1"].append(record["lemma1_seconds"])
            adaptive[record["k"]]["eq34"].append(record["eq34_seconds"])
            adaptive_point = (record["m"], record["n"], record["r"])

    ax = axes[1]
    for index, n_value in enumerate(PHOTON_SERIES):
        rs = sorted(r for (n_key, r) in photon if n_key == n_value)
        times = [np.median(photon[(n_value, r)]) * 1e3 for r in rs]
        ax.plot(
            rs,
            times,
            color=SERIES_COLORS[index],
            marker=SERIES_MARKERS[index],
            label=f"n = {n_value}",
        )
        peak = int(np.argmax(times))
        ax.annotate(
            f"n={n_value}",
            (rs[peak], times[peak]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
            color=TEXT_PRIMARY,
        )
    ax.set_yscale("log")
    ax.set_xlabel("r, photons detected in the adaptive measurements")
    ax.set_ylabel("median time per inner product (ms)")
    ax.set_title(
        "(b) Lemma 1 cost vs r (m = 2n, k = 2)\nterms C(n, r)^2 peak at r = n/2"
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, fontsize=8)

    ax = axes[2]
    ks = sorted(adaptive)
    for index, (method, label) in enumerate(
        (("lemma1", "Lemma 1 (Eq. 35)"), ("eq34", "Eq. 34 sum over s"))
    ):
        times = [np.median(adaptive[k][method]) * 1e3 for k in ks]
        ax.plot(
            ks,
            times,
            color=SERIES_COLORS[index],
            marker=SERIES_MARKERS[index],
            linestyle="-" if index == 0 else "--",
            label=label,
        )
    ax.set_ylim(bottom=0)
    ax.set_xlabel("k, adaptive measurements")
    ax.set_ylabel("median time per inner product (ms)")
    m_fixed, n_fixed, r_fixed = adaptive_point
    ax.set_title(
        f"(c) Dependence on k at (m, n, r) = ({m_fixed}, {n_fixed}, {r_fixed})"
    )
    ax.legend(loc="upper right")

    seeds = len({record["seed"] for record in overlap["records"]})
    scope_footer(figure, seeds)
    figure.tight_layout()
    save(
        figure,
        [args.scaling_probability, args.scaling_overlap],
        args.results,
        "classical_cost",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
