"""Statistics and figures for a finished final-comparison sweep.

Reads only structured artifacts of a passed sweep directory (``sweep_status.json``
and each run's ``metrics.json``), computes per-optimizer statistics over the
paired seeds, paired tests of every baseline against FQNGD and the steps needed to
reach cost targets, and saves figures plus ``statistics.json`` to the sweep
directory and to ``results/``.

Usage: ``python utils/plot_final_comparison.py <sweep_dir> <label>``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parents[1]
ORDER = ["sgd", "adagrad", "adam", "fqngd"]
PAPER_ACCURACY = {
    "e1": {"sgd": 98.48, "adagrad": 98.81, "adam": 98.87, "fqngd": 99.32},
    "e2": {"sgd": 97.86, "adagrad": 98.63, "adam": 98.71, "fqngd": 99.12},
}
PAPER_ACCURACY["merlin_e1"] = PAPER_ACCURACY["e1"]
SCOPE = "inferred-protocol, preliminary (5 paired seeds, one inferred circuit)"
# The MerLin run is an adaptation, never the original reproduction.
SCOPE_BY_TASK = {
    "merlin_e1": "MerLin photonic ADAPTATION (8 modes, 4 photons, UNBUNCHED), simulator only, "
    "reduced scope (E1), preliminary (5 paired seeds)"
}


def load_runs(sweep_dir: Path) -> dict:
    """Return ``{optimizer: {seed: metrics}}`` for the completed runs of a sweep."""
    status = json.loads((sweep_dir / "sweep_status.json").read_text())
    runs: dict = {}
    for run in status["runs"]:
        if run["status"] != "COMPLETED":
            raise RuntimeError(
                f"{run['run_id']} is {run['status']}; refusing a partial figure"
            )
        metrics = json.loads((sweep_dir / run["metrics_path"]).read_text())
        runs.setdefault(run["candidate"]["optimizer"], {})[run["seed"]] = metrics
    return runs


def paired_tests(runs: dict, reference: str = "fqngd") -> dict:
    """Paired comparison of each baseline against ``reference`` on test accuracy (points)."""
    seeds = sorted(runs[reference])
    ref = (
        np.array([runs[reference][s]["final"]["test"]["accuracy"] for s in seeds]) * 100
    )
    out = {}
    for name in ORDER:
        if name == reference:
            continue
        other = (
            np.array([runs[name][s]["final"]["test"]["accuracy"] for s in seeds]) * 100
        )
        diff = ref - other
        t_stat, t_p = stats.ttest_rel(ref, other)
        try:
            w_p = float(stats.wilcoxon(ref, other).pvalue)
        except ValueError:
            w_p = None
        out[name] = {
            "mean_diff_points_fqngd_minus_baseline": float(diff.mean()),
            "std_diff": float(diff.std(ddof=1)),
            "paired_t_p": float(t_p),
            "wilcoxon_p_exact_n5": w_p,
            "n_pairs": len(seeds),
            "fqngd_wins": int((diff > 0).sum()),
        }
    return out


def summarize(runs: dict, task: str) -> dict:
    """Aggregate accuracy, cost, steps-to-target and resource accounting per optimizer."""
    result = {
        "scope": SCOPE_BY_TASK.get(task, SCOPE),
        "optimizers": {},
        "paired_vs_fqngd": paired_tests(runs),
    }
    for name in ORDER:
        seeds = sorted(runs[name])
        acc = (
            np.array([runs[name][s]["final"]["test"]["accuracy"] for s in seeds]) * 100
        )
        cost = np.array([runs[name][s]["final"]["train"]["cost"] for s in seeds])
        targets: dict = {}
        for target in runs[name][seeds[0]]["steps_to_cost_target"]:
            reached = [runs[name][s]["steps_to_cost_target"][target] for s in seeds]
            targets[target] = {
                "reached": sum(v is not None for v in reached),
                "median_steps_of_reached": float(
                    np.median([v for v in reached if v is not None])
                )
                if any(v is not None for v in reached)
                else None,
            }
        result["optimizers"][name] = {
            "lr": runs[name][seeds[0]]["lr"],
            "test_accuracy_percent": {
                "mean": float(acc.mean()),
                "std": float(acc.std(ddof=1)),
            },
            "train_cost_final": {
                "mean": float(cost.mean()),
                "std": float(cost.std(ddof=1)),
            },
            "steps_to_cost_target": targets,
            "resources": runs[name][seeds[0]]["resources"],
            "paper_test_accuracy_percent": PAPER_ACCURACY[task][name],
            "gap_to_paper_points": float(PAPER_ACCURACY[task][name] - acc.mean()),
        }
    return result


def plot(
    runs: dict, summary: dict, task: str, label: str, out_dirs: list[Path]
) -> None:
    """Cost curves (Fig. 5 analogue) and test-accuracy bars against the paper."""
    colors = {
        "sgd": "#8c8c8c",
        "adagrad": "#d98e04",
        "adam": "#2a9d8f",
        "fqngd": "#c0392b",
    }
    fig, (ax_cost, ax_acc) = plt.subplots(1, 2, figsize=(11, 4.2))
    for name in ORDER:
        curves = np.array([runs[name][s]["cost_curve"] for s in sorted(runs[name])])
        steps = np.arange(curves.shape[1])
        mean, std = curves.mean(0), curves.std(0, ddof=1)
        ax_cost.plot(
            steps,
            mean,
            color=colors[name],
            label=f"{name} (lr {summary['optimizers'][name]['lr']})",
        )
        ax_cost.fill_between(
            steps, mean - std, mean + std, color=colors[name], alpha=0.15
        )
    ax_cost.set(
        xlabel="global update",
        ylabel="training cost",
        title=f"{label}: cost vs update (mean ± std, 5 seeds)",
    )
    ax_cost.set_yscale("log")
    ax_cost.legend()
    x = np.arange(len(ORDER))
    ours = [summary["optimizers"][n]["test_accuracy_percent"] for n in ORDER]
    ax_acc.bar(
        x - 0.2,
        [o["mean"] for o in ours],
        0.4,
        yerr=[o["std"] for o in ours],
        label="this reproduction",
        color="#4c78a8",
    )
    ax_acc.bar(
        x + 0.2,
        [PAPER_ACCURACY[task][n] for n in ORDER],
        0.4,
        label="paper (Tables 1-2, gate model)",
        color="#bbbbbb",
    )
    ax_acc.set_xticks(x, ORDER)
    lowest_bar = min(
        min(summary["optimizers"][n]["test_accuracy_percent"]["mean"] for n in ORDER),
        min(PAPER_ACCURACY[task].values()),
    )
    ax_acc.set_ylim(np.floor(lowest_bar - 2.0), 102.5)
    ax_acc.set_yticks(range(int(np.floor(lowest_bar - 2.0)), 101, 1))
    ax_acc.set(ylabel="test accuracy (%)", title="test accuracy vs paper")
    ax_acc.legend(loc="upper left", fontsize=8)
    fig.suptitle(f"Scope: {SCOPE_BY_TASK.get(task, SCOPE)}", fontsize=8, y=0.015)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for directory in out_dirs:
        directory.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            directory / f"final_comparison_{task}.png", dpi=150, bbox_inches="tight"
        )
    plt.close(fig)


def main(sweep_dir: Path, task: str) -> None:
    """Run the statistics and figures for ``sweep_dir`` and save them to both output places."""
    runs = load_runs(sweep_dir)
    summary = summarize(runs, task)
    out_dirs = [sweep_dir, PROJECT_DIR / "results"]
    plot(runs, summary, task, task.upper(), out_dirs)
    for directory in out_dirs:
        (directory / f"statistics_{task}.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
