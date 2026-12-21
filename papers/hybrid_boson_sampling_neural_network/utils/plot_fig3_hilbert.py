"""Fig. 3: accuracy against Hilbert-space dimension, and the modes x depth heatmap.

Usage (from the paper folder)::

    python utils/plot_fig3_hilbert.py --sweeps results/sweep_index.json

Panel (a) reads ``fig3a`` (MNIST, l = m, n <= m, 5 repetitions); panels (b) and (c)
read ``fig3b`` (MNIST, n = 3, m = 3..12, l = 1..12, 2 repetitions: ``partial``).
Panel (c) is reproduced minus the paper's heatmap values read off Fig. 3b.
"""

from __future__ import annotations

import sys
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path[:0] = [str(Path(__file__).resolve().parents[i]) for i in (1, 3)]

from lib.reporting import (  # noqa: E402
    PAPER_FIG3B,
    PHOTON_COLORS,
    PHOTON_MARKERS,
    load_sweep_index,
    mean_std_by,
    save_figure,
    scope_label,
    scope_note,
    style_axes,
    sweep_metrics,
)


def main(argv: list[str] | None = None) -> int:
    index = load_sweep_index(argv, __doc__.splitlines()[0])
    figure, (axes_a, axes_b, axes_c) = plt.subplots(1, 3, figsize=(17, 5.2))

    stats = mean_std_by(
        sweep_metrics(index["fig3a"])["records"],
        key=lambda r: (r["n_photons"], r["n_modes"]),
        value=lambda r: r["test_accuracy"],
    )
    for n in sorted({n for n, _ in stats}):
        points = sorted(
            (comb(m + n - 1, n), *stats[(n, m)]) for nn, m in stats if nn == n
        )
        dims, means, stds = zip(*points)
        axes_a.errorbar(
            dims,
            means,
            yerr=stds,
            color=PHOTON_COLORS[n - 1],
            marker=PHOTON_MARKERS[n - 1],
            linestyle="none",
            capsize=2,
            label=f"n = {n}",
        )
    axes_a.set_xscale("log")
    axes_a.set_xlabel("Hilbert-space dimension C(m+n-1, n)")
    axes_a.set_ylabel("Test accuracy (%)")
    axes_a.set_title(f"(a) MNIST, 2 ≤ m ≤ 12, l = m [{scope_label(index['fig3a'])}]")
    axes_a.legend(frameon=False, loc="lower right")
    style_axes(axes_a)

    heat = mean_std_by(
        sweep_metrics(index["fig3b"])["records"],
        key=lambda r: (r["n_modes"], r["depth"]),
        value=lambda r: r["test_accuracy"],
    )
    modes = sorted({m for m, _ in heat})
    depths = sorted({d for _, d in heat})
    ours = np.array([[heat[(m, d)][0] for d in depths] for m in modes])
    paper = np.array(
        [[np.nan if v is None else v for v in PAPER_FIG3B[m]] for m in modes]
    )
    extent = (depths[0] - 0.5, depths[-1] + 0.5, modes[0] - 0.5, modes[-1] + 0.5)

    image = axes_b.imshow(
        ours,
        origin="lower",
        cmap="Blues",
        vmin=0,
        vmax=100,
        extent=extent,
        aspect="auto",
    )
    for i, m in enumerate(modes):
        for j, d in enumerate(depths):
            axes_b.text(
                d,
                m,
                f"{ours[i, j]:.0f}",
                ha="center",
                va="center",
                fontsize=6.5,
                color="white" if ours[i, j] > 60 else "#191919",
            )
    # Full connectivity between the first and last mode needs l >= m - 1.
    axes_b.step(
        [m - 1 + 0.5 for m in modes], modes, where="mid", color="#ec4647", linewidth=1.5
    )
    figure.colorbar(image, ax=axes_b, label="Test accuracy (%)")
    axes_b.set_xlabel("Depth l")
    axes_b.set_ylabel("Modes m")
    axes_b.set_title(
        f"(b) n = 3, reproduced [{scope_label(index['fig3b'])}: 2 repetitions]"
    )

    difference = ours - paper
    limit = np.nanmax(np.abs(difference))
    image = axes_c.imshow(
        difference,
        origin="lower",
        cmap="RdBu",
        vmin=-limit,
        vmax=limit,
        extent=extent,
        aspect="auto",
    )
    for i, m in enumerate(modes):
        for j, d in enumerate(depths):
            if not np.isnan(difference[i, j]):
                axes_c.text(
                    d,
                    m,
                    f"{round(difference[i, j]) + 0:+d}",
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color="#191919",
                )
    figure.colorbar(image, ax=axes_c, label="Reproduced - paper (points)")
    axes_c.set_xlabel("Depth l")
    axes_c.set_ylabel("Modes m")
    axes_c.set_title("(c) Reproduced minus paper (paper read off Fig. 3b)")
    for axes in (axes_b, axes_c):
        axes.set_xticks(depths)
        axes.set_yticks(modes)

    figure.suptitle("Fig. 3: Hilbert-space dimension and circuit size (MNIST)")
    figure.tight_layout(rect=(0, 0.02, 1, 0.95))
    scope_note(figure, "red line: l = m - 1 (full connectivity)")
    for path in save_figure(figure, "fig3_hilbert", [index["fig3a"], index["fig3b"]]):
        print(path)
    print(
        f"Fig. 3b: mean |reproduced - paper| = {np.nanmean(np.abs(difference)):.2f} points, "
        f"max = {limit:.1f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
