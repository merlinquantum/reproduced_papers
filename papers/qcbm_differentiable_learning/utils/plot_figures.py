"""Plot the Phase 3 figures (analogues of paper Figs. 3-7) from structured artifacts.

Reads ``metrics.json``/``losses.csv`` under ``--sweeps-root`` and the E6 run passed with
``--e6-run-dir``. Figures are saved to ``--out-dir`` (the curated ``results/`` folder) and
mirrored into each sweep directory's own ``figures/`` folder.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qcbm_differentiable_learning.lib.data import gaussian_mixture_distribution  # noqa: E402

SCOPE = "REPRODUCTION (multi-seed, own simulator); paper values are single runs"


def run_dirs(sweep_dir: Path) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = {}
    for metrics_path in sorted(sweep_dir.glob("runs/*/run_*/metrics.json")):
        candidate = metrics_path.parents[1].name.rsplit("_s", 1)[0]
        groups.setdefault(candidate, []).append(metrics_path.parent)
    return groups


def load_metrics(run_dir: Path) -> dict:
    return json.loads((run_dir / "metrics.json").read_text())


def load_loss(run_dir: Path) -> np.ndarray:
    return np.genfromtxt(run_dir / "losses.csv", delimiter=",", names=True)[
        "loss_exact"
    ]


def save(fig, name: str, out_dir: Path, mirror_dirs: list[Path]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.text(0.01, -0.06, SCOPE, fontsize=6, color="gray")
    fig.savefig(out_dir / name, dpi=150, bbox_inches="tight")
    for mirror in mirror_dirs:
        (mirror / "figures").mkdir(parents=True, exist_ok=True)
        shutil.copy(out_dir / name, mirror / "figures" / name)
    plt.close(fig)


def plot_loss_curves(sweeps_root: Path, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, sweep, title in (
        (axes[0], "s1_e2_bas_original", "Adam / L-BFGS-B (Fig. 3a analogue)"),
        (axes[1], "s3_e3_bas_cmaes", "CMA-ES (Fig. 3b analogue)"),
    ):
        for candidate, dirs in run_dirs(sweeps_root / sweep).items():
            curves = [load_loss(d) for d in dirs]
            length = min(map(len, curves))
            stacked = np.stack([c[:length] for c in curves])
            ax.plot(np.median(stacked, axis=0), label=candidate)
            ax.fill_between(
                np.arange(length), stacked.min(0), stacked.max(0), alpha=0.15
            )
        ax.set_yscale("log")
        ax.set_xlabel("optimizer step")
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("exact squared MMD (median, min-max over seeds)")
    save(
        fig,
        "fig3_loss_curves.png",
        out_dir,
        [sweeps_root / "s1_e2_bas_original", sweeps_root / "s3_e3_bas_cmaes"],
    )


def plot_valid_rates(sweeps_root: Path, out_dir: Path) -> None:
    labels, values = [], []
    mirrors = []
    for sweep in ("s1_e2_bas_original", "s3_e3_bas_cmaes", "s1b_lbfgsb_many_inits"):
        mirrors.append(sweeps_root / sweep)
        for candidate, dirs in run_dirs(sweeps_root / sweep).items():
            labels.append(f"{candidate}\n({sweep.split('_')[0]})")
            values.append([load_metrics(d)["final"]["valid_rate"] for d in dirs])
    fig, ax = plt.subplots(figsize=(10, 4))
    positions = np.arange(len(values))
    ax.boxplot(values, positions=positions, widths=0.5)
    for pos, vals in zip(positions, values):
        ax.scatter(np.full(len(vals), pos), vals, s=10, alpha=0.6, zorder=3)
    for name, paper in (("adam_n2000", 0.886), ("adam_n20000", 0.924)):
        for pos, label in zip(positions, labels):
            if label.startswith(name + "\n"):
                ax.scatter([pos], [paper], marker="*", s=120, color="red", zorder=4)
    ax.set_xticks(positions, labels, fontsize=6, rotation=45, ha="right")
    ax.set_ylabel("valid-pattern rate")
    ax.set_title("Fig. 4 analogue (red stars: paper single-run values)", fontsize=9)
    save(fig, "fig4_valid_rates.png", out_dir, mirrors)


def plot_depth_sweep(sweeps_root: Path, out_dir: Path) -> None:
    sweep_dir = sweeps_root / "s2_e4_bas_depth"
    depths, mmd, kl = [], [], []
    for candidate, dirs in run_dirs(sweep_dir).items():
        for d in dirs:
            final = load_metrics(d)["final"]
            depths.append(int(candidate.split("_")[1]))
            mmd.append(final["mmd_to_target"])
            kl.append(final["kl_target_to_model"])
    depths, mmd, kl = map(np.asarray, (depths, mmd, kl))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, vals, label in (
        (axes[0], mmd, "squared MMD"),
        (axes[1], kl, "KL(target || model)"),
    ):
        ax.scatter(depths, vals, s=12, alpha=0.6)
        ax.plot(
            sorted(set(depths)),
            [np.exp(np.log(vals[depths == k]).mean()) for k in sorted(set(depths))],
            "k-",
        )
        ax.set_yscale("log")
        ax.set_xlabel("circuit depth d")
        ax.set_ylabel(label)
    axes[0].set_title("Fig. 5 analogue (line: geometric mean over seeds)", fontsize=9)
    save(fig, "fig5_depth_sweep.png", out_dir, [sweep_dir])


def plot_mixture_histogram(sweeps_root: Path, out_dir: Path) -> None:
    sweep_dir = sweeps_root / "s4_e5_gaussian_mixture_lr"
    summary = json.loads((sweep_dir / "summary.json").read_text())
    selected = summary["selected_candidates"][0]
    dirs = run_dirs(sweep_dir)[selected]
    best = min(dirs, key=lambda d: load_metrics(d)["final"]["mmd_to_validation"])
    model = np.load(best / "probabilities_final.npy")
    target = gaussian_mixture_distribution(int(np.log2(model.size)))
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(np.arange(model.size), target, width=1.0, alpha=0.5, label="target")
    ax.step(
        np.arange(model.size),
        model,
        where="mid",
        color="C1",
        label=f"QCBM ({selected})",
    )
    ax.set_xlabel("integer value of the bit string")
    ax.set_ylabel("probability")
    ax.set_title(
        "Fig. 6 analogue: best-validation run of the selected candidate", fontsize=9
    )
    ax.legend()
    save(fig, "fig6_mixture_histogram.png", out_dir, [sweep_dir])


def plot_gradient_stats(e6_run_dir: Path, out_dir: Path) -> None:
    metrics = load_metrics(e6_run_dir)
    groups = metrics["layer_groups"]
    points = metrics["variance_vs_measurements"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar([g["group"] for g in groups], [g["std"] for g in groups])
    axes[0].set_xlabel("layer group (10 layers each)")
    axes[0].set_ylabel("std of gradient")
    axes[0].set_title("Fig. 7 analogue: no vanishing gradient at depth 100", fontsize=9)
    axes[1].loglog(
        [p["measurement_batch_size"] for p in points],
        [p["mean_variance"] for p in points],
        "o-",
    )
    axes[1].set_xlabel("measurement batch size N")
    axes[1].set_ylabel("mean variance of gradient estimate")
    axes[1].set_title(
        f"log-log slope {metrics['variance_loglog_slope']:.2f}", fontsize=9
    )
    save(fig, "fig7_gradient_stats.png", out_dir, [e6_run_dir.parent])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweeps-root", type=Path, required=True)
    parser.add_argument("--e6-run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    plot_loss_curves(args.sweeps_root, args.out_dir)
    plot_valid_rates(args.sweeps_root, args.out_dir)
    plot_depth_sweep(args.sweeps_root, args.out_dir)
    plot_mixture_histogram(args.sweeps_root, args.out_dir)
    plot_gradient_stats(args.e6_run_dir, args.out_dir)


if __name__ == "__main__":
    main()
