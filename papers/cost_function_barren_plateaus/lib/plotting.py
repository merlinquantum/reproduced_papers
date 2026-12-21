"""Per-run figures. Sweep-level figures (Fig. 5 grid, Fig. 6) live in ``utils/``.

Colour convention follows the paper's Fig. 5: global cost in crimson, local
cost in blue.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

logger = logging.getLogger(__name__)

GLOBAL_COLOR = "#a8325a"
LOCAL_COLOR = "#3f51a3"


def _save(figure, path: Path) -> str:
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)
    logger.info("ARTIFACT_WRITTEN | path=%s", path.name)
    return path.name


def plot_warmup(
    run_dir: Path, rows: list[dict], landscape_path: Path
) -> dict[str, str]:
    """Warm-up variance vs n against closed forms, and the Fig. 2 landscape slices."""
    n = np.array([r["n_qubits"] for r in rows])
    figure, axis = plt.subplots(figsize=(5, 3.6))
    for cost, color in (("global", GLOBAL_COLOR), ("local", LOCAL_COLOR)):
        variance = np.array([r[f"{cost}_variance"] for r in rows])
        errors = np.array(
            [
                variance - [r[f"{cost}_variance_ci_low"] for r in rows],
                [r[f"{cost}_variance_ci_high"] for r in rows] - variance,
            ]
        )
        axis.errorbar(
            n,
            variance,
            yerr=errors,
            fmt="o",
            color=color,
            label=f"$C_{{{cost[0].upper()}}}$ sampled",
        )
        axis.plot(
            n,
            [r[f"{cost}_closed_form"] for r in rows],
            "--",
            color=color,
            label="closed form",
        )
    axis.set_yscale("log")
    axis.set_xlabel("number of qubits n")
    axis.set_ylabel(r"Var$[\partial_{\theta^1} C]$")
    axis.set_title("Warm-up example (partial: E1)")
    axis.legend(fontsize=8)
    outputs = {"variance_figure": _save(figure, run_dir / "warmup_variance.png")}

    data = np.load(landscape_path)
    grid = data["grid"]
    theta_1, theta_2 = np.meshgrid(grid, grid, indexing="ij")
    scatter = data["scatter"]
    figure = plt.figure(figsize=(10, 4))
    keys = sorted(
        {int(k.split("_n")[-1]) for k in data.files if k.startswith("global_surface_n")}
    )
    for panel, cost in enumerate(("global", "local"), start=1):
        axis = figure.add_subplot(1, 2, panel, projection="3d")
        for n_qubits, color in zip(keys, ("tab:blue", "tab:orange")):
            axis.plot_surface(
                theta_1,
                theta_2,
                data[f"{cost}_surface_n{n_qubits}"],
                alpha=0.35,
                color=color,
            )
            axis.scatter(
                scatter[:, 0],
                scatter[:, 1],
                data[f"{cost}_points_n{n_qubits}"],
                s=4,
                color="k",
            )
        axis.set_xlabel(r"$\theta_1$")
        axis.set_ylabel(r"$\theta_2$")
        axis.set_title(f"$C_{{{cost[0].upper()}}}$, n = {keys}")
    outputs["landscape_figure"] = _save(figure, run_dir / "fig2_landscape.png")
    return outputs


def plot_narrow_gorge(run_dir: Path, rows: list[dict]) -> dict[str, str]:
    """Monte-Carlo probabilities against the Proposition 1 bounds."""
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for axis, cost in zip(axes, ("global", "local")):
        selected = [r for r in rows if r["cost"] == cost]
        for delta in sorted({r["delta"] for r in selected}):
            subset = [r for r in selected if r["delta"] == delta]
            n = [r["n_qubits"] for r in subset]
            line = axis.plot(
                n,
                [max(r["probability"], 1e-12) for r in subset],
                "o-",
                label=f"δ={delta}",
            )
            axis.plot(n, [r["bound"] for r in subset], "--", color=line[0].get_color())
        axis.set_yscale("log" if cost == "global" else "linear")
        axis.set_xlabel("n")
        axis.set_ylabel(r"Pr$\{C \leq \delta\}$")
        axis.set_title(f"{cost} cost (dashed: Prop. 1 bound)")
        axis.legend(fontsize=7)
    return {"figure": _save(figure, run_dir / "narrow_gorge.png")}


def plot_haar_variance(run_dir: Path, rows: list[dict]) -> dict[str, str]:
    """Sampled variance vs n per depth with Theorem 1 (upper) and Theorem 2 (lower) bounds."""
    layer_values = sorted({r["layers"] for r in rows})
    figure, axes = plt.subplots(
        1, len(layer_values), figsize=(4 * len(layer_values), 3.6), squeeze=False
    )
    for axis, n_layers in zip(axes[0], layer_values):
        subset = [r for r in rows if r["layers"] == n_layers]
        n = np.array([r["n_qubits"] for r in subset])
        for cost, color, bound_key in (
            ("global", GLOBAL_COLOR, "theorem1_upper_bound"),
            ("local", LOCAL_COLOR, "theorem2_lower_bound"),
        ):
            variance = np.array([r[f"{cost}_variance"] for r in subset])
            axis.plot(
                n,
                variance,
                "o-",
                color=color,
                label=f"$C_{{{cost[0].upper()}}}$ sampled",
            )
            bound = np.array([r[bound_key] for r in subset], float)
            positive = bound > 0
            axis.plot(n[positive], bound[positive], "--", color=color, label="bound")
        axis.set_yscale("log")
        axis.set_xlabel("n")
        axis.set_title(f"L = {n_layers}")
    axes[0][0].set_ylabel(r"Var$[\partial_\nu C]$")
    axes[0][0].legend(fontsize=7)
    return {"figure": _save(figure, run_dir / "haar_variance.png")}


def plot_autoencoder_variance(run_dir: Path, rows: list[dict]) -> dict[str, str]:
    """Exact gradient variance of the autoencoder costs vs n_B."""
    figure, axis = plt.subplots(figsize=(5, 3.6))
    for rule, marker in zip(sorted({r["parameter_rule"] for r in rows}), "os^v"):
        subset = [r for r in rows if r["parameter_rule"] == rule]
        n_b = [r["n_b"] for r in subset]
        for cost, color in (("global", GLOBAL_COLOR), ("local", LOCAL_COLOR)):
            values = [max(r[f"{cost}_variance"], 1e-300) for r in subset]
            axis.plot(n_b, values, marker + "-", color=color, label=f"{cost}, {rule}")
    axis.set_yscale("log")
    axis.set_xlabel("$n_B$")
    axis.set_ylabel(r"Var$[\partial C']$")
    axis.legend(fontsize=7)
    return {"figure": _save(figure, run_dir / "autoencoder_variance.png")}


def plot_training_run(
    run_dir: Path, records: list[dict], cost: str, n_b: int
) -> dict[str, str]:
    """Exact training cost vs iteration for one run, with the shot schedule."""
    iterations = [r["iteration"] for r in records]
    figure, axis = plt.subplots(figsize=(5, 3.6))
    color = GLOBAL_COLOR if cost == "global" else LOCAL_COLOR
    axis.semilogy(
        iterations, [max(r["exact_training_cost"], 1e-16) for r in records], color=color
    )
    axis.set_xlabel("iterations")
    axis.set_ylabel("exact cost")
    axis.set_title(f"{cost} cost, $n_B$ = {n_b}")
    twin = axis.twinx()
    twin.semilogy(
        iterations, [r["shots_per_evaluation"] for r in records], color="gray", lw=0.8
    )
    twin.set_ylabel("shots / evaluation", color="gray")
    return {"figure": _save(figure, run_dir / "training_curve.png")}
