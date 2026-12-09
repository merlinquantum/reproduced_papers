"""Plot an E1 (KS) comparison sweep: per-seed metrics, spectra, value PDFs, rollouts.

Reads only structured artifacts (``sweep_status.json``, each run's
``metrics.json`` and ``rollout_curves_test.npz``) from the sweep directory passed
on the command line, and writes the same figures to ``<sweep>/analysis/`` and to
the curated ``--out`` directory (normally ``results/``).

Figures
-------
``e1_sweep_metrics.png``
    Test metrics per arm: one dot per seed (mean over 30 test trajectories),
    bar = mean over seeds. Lower is better for every panel.
``e1_sweep_statistics.png``
    Time-averaged energy spectrum and value PDF of 500-step test rollouts
    (averaged over seeds) against the ground truth.
``e1_sweep_rollouts.png``
    Space-time diagram of the first test trajectory for each arm (seed 0).

Usage::

    python utils/plot_e1_sweep.py --sweep-dir outdir/sweeps/e1_main_<ts> --out results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

METRIC_PANELS = [
    ("mse_first_k", "Field MSE, first 100 steps"),
    ("spectrum_log_mse", "MSE of log10 E(k)"),
    ("pdf_js", "Value-PDF Jensen–Shannon"),
    ("tail_prob_abs_error", "Tail-probability error |u|>4"),
    ("autocorr_rel_error", "Autocorrelation rel. error"),
    ("pdf_w1", "Value-PDF Wasserstein-1"),
]
ARM_LABELS = {
    "A0_none": "A0 no prior",
    "A1_qcbm": "A1 QCBM (240 p)",
    "A2_empirical": "A2 empirical hist.",
    "A3_gmm": "A3 GMM",
    "A5_uniform": "A5 uniform",
}
# Okabe–Ito colours, stable per arm across figures.
ARM_COLORS = {
    "A0_none": "#000000",
    "A1_qcbm": "#0072B2",
    "A2_empirical": "#E69F00",
    "A3_gmm": "#009E73",
    "A5_uniform": "#CC79A7",
}
SCOPE_LABEL = "partial · reduced-scope (25% traj., 30 epochs, released λ, 3 seeds)"


def collect_runs(sweep_dir: Path) -> dict[str, list[dict]]:
    """Return ``{candidate: [run records sorted by seed]}`` for completed runs."""
    status = json.loads((sweep_dir / "sweep_status.json").read_text())
    runs: dict[str, list[dict]] = {}
    for entry in status["runs"]:
        if entry["status"] != "COMPLETED":
            raise ValueError(f"Refusing to plot a non-completed run: {entry}")
        run_dir = sweep_dir / entry["run_dir"]
        runs.setdefault(entry["candidate"], []).append(
            {
                "seed": int(entry["seed"]),
                "metrics": json.loads((run_dir / "metrics.json").read_text()),
                "curves": dict(np.load(run_dir / "rollout_curves_test.npz")),
            }
        )
    for records in runs.values():
        records.sort(key=lambda record: record["seed"])
    return runs


def plot_metrics(runs: dict, title: str) -> plt.Figure:
    """Dot-per-seed panel figure of the test metrics."""
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    arms = list(runs)
    for axis, (metric, label) in zip(axes.flat, METRIC_PANELS):
        for position, arm in enumerate(arms):
            values = [
                r["metrics"]["evaluation"]["test"][metric]["mean"] for r in runs[arm]
            ]
            axis.bar(
                position,
                np.mean(values),
                color=ARM_COLORS[arm],
                alpha=0.25,
                width=0.7,
            )
            axis.scatter(
                [position] * len(values), values, color=ARM_COLORS[arm], zorder=3
            )
        axis.set_xticks(range(len(arms)), [ARM_LABELS[a] for a in arms], rotation=25)
        axis.set_title(label)
        axis.grid(axis="y", alpha=0.3)
    fig.suptitle(
        f"{title}\nTest rollouts, dots = seeds, bars = seed mean · {SCOPE_LABEL}"
    )
    fig.tight_layout()
    return fig


def plot_statistics(runs: dict, title: str) -> plt.Figure:
    """Spectrum and log value-PDF of rollouts against the truth."""
    fig, (ax_spec, ax_pdf) = plt.subplots(1, 2, figsize=(13, 4.8))
    first = next(iter(runs.values()))[0]["curves"]
    wavenumbers = np.arange(1, first["spectrum_true"].size + 1)
    ax_spec.loglog(
        wavenumbers, first["spectrum_true"], color="#777777", lw=3, label="KS data"
    )
    edges = first["pdf_edges"]
    centers = 0.5 * (edges[1:] + edges[:-1])
    ax_pdf.semilogy(centers, first["pdf_true"], color="#777777", lw=3, label="KS data")
    for arm, records in runs.items():
        spectrum = np.mean([r["curves"]["spectrum_pred"] for r in records], axis=0)
        pdf = np.mean([r["curves"]["pdf_pred"] for r in records], axis=0)
        ax_spec.loglog(
            wavenumbers, spectrum, color=ARM_COLORS[arm], label=ARM_LABELS[arm]
        )
        ax_pdf.semilogy(
            centers,
            np.where(pdf > 0, pdf, np.nan),
            color=ARM_COLORS[arm],
            label=ARM_LABELS[arm],
        )
    ax_spec.set(
        xlabel="wavenumber index k",
        ylabel="time-averaged E(k)",
        title="Energy spectrum",
    )
    ax_pdf.set(
        xlabel="u",
        ylabel="PDF",
        title="Value PDF (pooled test rollouts; edge bins hold |u| > 8)",
    )
    for axis in (ax_spec, ax_pdf):
        axis.grid(alpha=0.3, which="both")
        axis.legend(fontsize=8)
    fig.suptitle(f"{title}\n500-step test rollouts, mean over seeds · {SCOPE_LABEL}")
    fig.tight_layout()
    return fig


def plot_rollouts(runs: dict, title: str) -> plt.Figure:
    """Space-time diagrams: truth and each arm's seed-0 rollout of test trajectory 0."""
    arms = list(runs)
    truth = runs[arms[0]][0]["curves"]["example_truth"]
    fields = [("KS data", truth)] + [
        (ARM_LABELS[arm], runs[arm][0]["curves"]["example_prediction"]) for arm in arms
    ]
    limit = float(np.abs(truth).max())
    fig, axes = plt.subplots(
        1,
        len(fields),
        figsize=(3.2 * len(fields), 4.6),
        sharey=True,
        layout="constrained",
    )
    for axis, (label, field) in zip(axes, fields):
        image = axis.imshow(
            field, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit
        )
        axis.set(title=label, xlabel="x index")
    axes[0].set_ylabel("rollout step")
    fig.colorbar(image, ax=axes, shrink=0.8, label="u (clipped to data range)")
    fig.suptitle(f"{title}\nTest trajectory 0, seed 0 · {SCOPE_LABEL}")
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweep-dir", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path, required=True, help="Curated output directory"
    )
    args = parser.parse_args()
    runs = collect_runs(args.sweep_dir)
    title = f"E1 Kuramoto–Sivashinsky · sweep {args.sweep_dir.name}"
    figures = {
        "e1_sweep_metrics.png": plot_metrics(runs, title),
        "e1_sweep_statistics.png": plot_statistics(runs, title),
        "e1_sweep_rollouts.png": plot_rollouts(runs, title),
    }
    destinations = [args.sweep_dir / "analysis", args.out]
    for destination in destinations:
        destination.mkdir(parents=True, exist_ok=True)
    for name, figure in figures.items():
        for destination in destinations:
            figure.savefig(destination / name, dpi=150, bbox_inches="tight")
        plt.close(figure)
        print(f"wrote {name} to {', '.join(str(d) for d in destinations)}")


if __name__ == "__main__":
    main()
