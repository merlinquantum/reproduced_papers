"""Figures for the reproduction, built only from sweep artifacts.

Every figure reads a sweep directory written by ``utils/run_sweep.py``
(``summary.json`` plus each run's ``.npz``), never a hard-coded run, and is
saved both next to the sweep (``<sweep_dir>/figures/``) and under the paper's
``results/``. Each figure carries a result-scope label (``paper-accurate``,
``partial RED-tier run``, ``preliminary``) as required by the reproduction
policy, and the paper's values read from its Fig. 2 where they exist.
"""

from __future__ import annotations

import json
import math
import textwrap
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PAPER_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PAPER_DIR / "results"

# Values read by eye from the paper's Fig. 2 (LOG.md, Experiment Inventory).
PAPER_FIG2A_PLATEAU_BITS = {6: 5.2, 8: 7.2, 10: 9.2, 12: 11.2}
PAPER_FIG2C_DEPTH34_SUCCESS = {6: 0.57, 8: 0.5, 10: 0.5, 12: 0.5}
PAPER_FIG2D_LARGE_DEPTH_SUCCESS = {6: 0.9, 8: 0.8, 10: 0.75, 12: 0.7}


def load_summary(sweep_dir: Path) -> dict[str, Any]:
    """Read ``summary.json`` of a finished (complete or partial) sweep.

    Raises
    ------
    FileNotFoundError
        If the sweep has no summary (still running or failed before it).
    """
    path = Path(sweep_dir) / "summary.json"
    if not path.is_file():
        raise FileNotFoundError(f"No summary.json in {sweep_dir}")
    return json.loads(path.read_text(encoding="utf-8"))


def completed_runs(sweep_dir: Path) -> list[dict[str, Any]]:
    """Completed runs of a sweep with their absolute run directories and metrics.

    Uses ``summary.json`` when the sweep has ended. For a sweep still running
    (interim, partial figures) it falls back to ``sweep_status.json`` and reads
    each COMPLETED run's ``metrics.json``.
    """
    sweep_dir = Path(sweep_dir)
    if (sweep_dir / "summary.json").is_file():
        runs = load_summary(sweep_dir)["runs"]
    else:
        status = json.loads(
            (sweep_dir / "sweep_status.json").read_text(encoding="utf-8")
        )
        runs = []
        for entry in status["runs"]:
            record = dict(entry)
            if entry["status"] == "COMPLETED":
                record["metrics"] = json.loads(
                    (sweep_dir / entry["metrics_path"]).read_text(encoding="utf-8")
                )
            runs.append(record)
    return [
        {**run, "path": sweep_dir / run["run_dir"]}
        for run in runs
        if run["status"] == "COMPLETED"
    ]


def save_figure(figure: plt.Figure, name: str, sweep_dirs: list[Path]) -> list[Path]:
    """Save ``name``.png next to each sweep and under ``results/``."""
    targets = [Path(d) / "figures" for d in sweep_dirs] + [RESULTS_DIR]
    written = []
    for target in targets:
        target.mkdir(parents=True, exist_ok=True)
        path = target / f"{name}.png"
        figure.savefig(path, dpi=150, bbox_inches="tight")
        written.append(path)
    plt.close(figure)
    return written


def _scope_note(axis: plt.Axes, text: str) -> None:
    """Print the result-scope label as a wrapped caption under the figure."""
    axis.figure.text(
        0.01,
        -0.01,
        textwrap.fill(text, 120),
        ha="left",
        va="top",
        fontsize=7,
        color="0.35",
    )


def plot_fig2a_loe(
    sweep_dir: Path,
    scope: str,
    control_sweep_dir: Path | None = None,
    operator: str = "W_univ",
    entropy: str = "S1",
) -> list[Path]:
    """Fig. 2a: half-cut LOE vs depth for each n, with the Page value and paper plateaus.

    Parameters
    ----------
    sweep_dir : Path
        E7 sweep over n (HEA circuits).
    scope : str
        Result-scope label printed on the figure.
    control_sweep_dir : Path or None
        Optional E7 sweep with Clifford circuits (zero-LOE control).
        Default value is None.
    operator : str
        ``"W_univ"`` or ``"Z_U"``. Default value is ``"W_univ"``.
    entropy : str
        ``"S1"`` (von Neumann) or ``"S2"`` (Renyi-2). Default value is ``"S1"``.
    """
    figure, axis = plt.subplots(figsize=(6.0, 4.2))
    colors = plt.get_cmap("viridis")
    runs = sorted(completed_runs(sweep_dir), key=lambda r: r["candidate"]["n_qubits"])
    for index, run in enumerate(runs):
        n_qubits = int(run["candidate"]["n_qubits"])
        data = np.load(run["path"] / "loe_vs_depth.npz")
        half = list(data["cuts"]).index(n_qubits // 2)
        values = data[f"{operator}_{entropy}"][:, :, half]
        depths = np.arange(values.shape[1])
        color = colors(index / max(1, len(runs) - 1))
        mean, std = values.mean(0), values.std(0)
        axis.plot(depths, mean, "o-", ms=3, color=color, label=f"n = {n_qubits}")
        axis.fill_between(depths, mean - std, mean + std, color=color, alpha=0.2)
        if entropy == "S1":
            page = n_qubits - 1 / (2 * math.log(2))
            axis.axhline(page, color=color, ls=":", lw=0.8)
        if n_qubits in PAPER_FIG2A_PLATEAU_BITS:
            axis.plot(
                depths[-1] + 0.6,
                PAPER_FIG2A_PLATEAU_BITS[n_qubits],
                marker="<",
                color=color,
                ms=6,
            )
    if control_sweep_dir is not None:
        for run in completed_runs(control_sweep_dir):
            n_qubits = int(run["candidate"]["n_qubits"])
            data = np.load(run["path"] / "loe_vs_depth.npz")
            half = list(data["cuts"]).index(n_qubits // 2)
            values = data[f"{operator}_{entropy}"][:, :, half]
            axis.plot(
                np.arange(values.shape[1]),
                values.mean(0),
                "x--",
                color="0.4",
                ms=3,
                lw=0.8,
                label=f"Clifford n = {n_qubits}",
            )
    axis.set_xlabel("circuit depth (HEA layers)")
    axis.set_ylabel(f"{entropy} of {operator} at the half cut (bits)")
    axis.set_title("Fig. 2a: local-operator entanglement vs depth")
    axis.legend(fontsize=7, ncol=2)
    _scope_note(
        axis,
        f"{scope}; band = std over circuits; dotted = Page value n - 1/(2 ln 2); "
        "< = paper plateau (read from Fig. 2a)",
    )
    return save_figure(
        figure,
        f"fig2a_loe_{operator}_{entropy}",
        [sweep_dir] + ([control_sweep_dir] if control_sweep_dir else []),
    )


def plot_fig2b_approximate_attack(sweep_dir: Path, scope: str) -> list[Path]:
    """Fig. 2b: approximate universal attack success vs normalised distance, with Eq. 22."""
    figure, axis = plt.subplots(figsize=(6.0, 4.2))
    colors = plt.get_cmap("viridis")
    runs = sorted(completed_runs(sweep_dir), key=lambda r: r["candidate"]["n_qubits"])
    distances = None
    for index, run in enumerate(runs):
        data = np.load(run["path"] / "approximate_universal_attack.npz")
        distances = data["distances"]
        success = data["success"].reshape(len(distances), -1)
        mean = np.nanmean(success, 1)
        std = np.nanstd(success, 1)
        color = colors(index / max(1, len(runs) - 1))
        n_qubits = run["candidate"]["n_qubits"]
        axis.errorbar(
            distances,
            mean,
            std,
            fmt="o-",
            ms=3,
            capsize=2,
            color=color,
            label=f"n = {n_qubits}",
        )
    if distances is not None:
        grid = np.linspace(0, distances.max(), 100)
        # Eq. 22 is derived as a lower bound (appendix: ">= 1 - 2 eps / pi").
        axis.plot(
            grid,
            1 - 2 * grid / math.pi,
            "k--",
            lw=1,
            label="Eq. 22 bound: 1 - 2 eps/pi",
        )
        # First order for W_approx = e^{-itP} W e^{itP}: the change of W^dag Z_U W
        # has two independent terms, so sigma ratio ~ sqrt(2) eps (LOG.md).
        axis.plot(
            grid,
            1 - np.arctan(math.sqrt(2) * grid) / math.pi,
            "k:",
            lw=1,
            label="first order: 1 - arctan(sqrt(2) eps)/pi",
        )
    axis.axhline(0.5, color="0.6", lw=0.8)
    axis.set_xlabel("normalised distance ||W_approx - W_univ||_F / sqrt(d)")
    axis.set_ylabel("attack success fraction")
    axis.set_title("Fig. 2b: approximate universal attacks")
    axis.legend(fontsize=7)
    _scope_note(axis, f"{scope}; error bars = std over circuits x attacks")
    return save_figure(figure, "fig2b_approximate_attack", [sweep_dir])


def plot_fig2c_product_adversary(sweep_dir: Path, scope: str) -> list[Path]:
    """Fig. 2c: trained product adversary success vs random-circuit depth."""
    figure, axis = plt.subplots(figsize=(6.0, 4.2))
    colors = plt.get_cmap("viridis")
    runs = sorted(
        completed_runs(sweep_dir),
        key=lambda r: (r["candidate"].get("n_qubits", 0), str(r["candidate"])),
    )
    for index, run in enumerate(runs):
        metrics = run["metrics"]
        depths = np.array(metrics["depths"])
        color = colors(index / max(1, len(runs) - 1))
        label = ", ".join(
            f"{key}={value}"
            for key, value in run["candidate"].items()
            if key != "scope"
        )
        label = f"{label} (seed {run['seed']})" if len(runs) > 4 else label
        axis.errorbar(
            depths,
            metrics["success"]["mean"],
            metrics["success"]["std"],
            fmt="o-",
            ms=3,
            capsize=2,
            color=color,
            label=label,
        )
        axis.plot(
            depths,
            metrics["random_perturbation_success"]["mean"],
            ":",
            color=color,
            lw=0.8,
        )
        n_qubits = run["candidate"].get("n_qubits")
        if n_qubits in PAPER_FIG2C_DEPTH34_SUCCESS:
            axis.plot(34.8, PAPER_FIG2C_DEPTH34_SUCCESS[n_qubits], "<", color=color)
    axis.axhline(0.5, color="0.6", lw=0.8)
    axis.set_xlabel("random brickwork depth")
    axis.set_ylabel("universal attack success fraction (test)")
    axis.set_title("Fig. 2c: product adversaries vs random classifiers")
    axis.legend(fontsize=7)
    _scope_note(
        axis,
        f"{scope}; error bars = std over circuits; dotted = random product "
        "perturbation; < = paper value at depth 34",
    )
    return save_figure(figure, "fig2c_product_adversary", [sweep_dir])


def plot_fig2d_mnist(sweep_dir: Path, scope: str) -> list[Path]:
    """Fig. 2d: product adversary success on trained MNIST classifiers vs depth.

    Quantum runs give one curve per n (mean over classifier seeds of the mean
    over adversaries); classical runs are drawn as horizontal reference bands
    per n (they do not depend on depth beyond the matched MLP width).
    """
    figure, (axis, accuracy_axis) = plt.subplots(
        1, 2, figsize=(10.0, 4.2), gridspec_kw={"width_ratios": [3, 2]}
    )
    colors = plt.get_cmap("viridis")
    runs = completed_runs(sweep_dir)
    sizes = sorted({int(r["candidate"]["n_qubits"]) for r in runs})
    for run in runs:
        n_qubits = int(run["candidate"]["n_qubits"])
        color = colors(sizes.index(n_qubits) / max(1, len(sizes) - 1))
        records = run["metrics"]["records"]
        by_model: dict[str, dict[int, list[dict]]] = {}
        for record in records:
            by_model.setdefault(
                "matched MLP"
                if record["model"].startswith("mlp_h")
                else record["model"],
                {},
            ).setdefault(record["depth"], []).append(record)
        for model, per_depth in by_model.items():
            depths = sorted(per_depth)
            success = [
                np.mean([r["attack_success_mean"] for r in per_depth[d]])
                for d in depths
            ]
            spread = [
                np.std([r["attack_success_mean"] for r in per_depth[d]]) for d in depths
            ]
            accuracy = [
                np.mean([r["accuracy"]["test"] for r in per_depth[d]]) for d in depths
            ]
            style = {"quantum": "o-", "logistic": "s:"}.get(model, "^--")
            label = f"{model} n = {n_qubits}"
            axis.errorbar(
                depths,
                success,
                spread,
                fmt=style,
                ms=3,
                capsize=2,
                color=color,
                label=label,
                alpha=1.0 if model == "quantum" else 0.6,
            )
            accuracy_axis.plot(
                depths,
                accuracy,
                style,
                ms=3,
                color=color,
                label=label,
                alpha=1.0 if model == "quantum" else 0.6,
            )
            if model == "quantum" and n_qubits in PAPER_FIG2D_LARGE_DEPTH_SUCCESS:
                axis.plot(
                    depths[-1] * 1.05,
                    PAPER_FIG2D_LARGE_DEPTH_SUCCESS[n_qubits],
                    "<",
                    color=color,
                )
    axis.axhline(0.5, color="0.6", lw=0.8)
    axis.set_xscale("log")
    accuracy_axis.set_xscale("log")
    axis.set_xlabel("classifier depth (brickwork layers)")
    axis.set_ylabel("universal attack success fraction (test)")
    axis.set_title("Fig. 2d: attacks on trained MNIST 0/1 classifiers")
    accuracy_axis.set_xlabel("classifier depth")
    accuracy_axis.set_ylabel("clean test accuracy")
    axis.legend(fontsize=6, ncol=2)
    _scope_note(
        axis,
        f"{scope}; error bars = std over classifier seeds; < = paper value at "
        "large depth (read from Fig. 2d); classical models use the matched "
        "additive budget",
    )
    return save_figure(figure, "fig2d_mnist_attack", [sweep_dir])


def plot_theorem_checks(
    green_sweep_dir: Path, failure_rate_sweep_dir: Path | None, scope: str
) -> list[Path]:
    """Four-panel summary of the analytic checks: E2 slopes, E4, E5 and E6."""
    runs = completed_runs(green_sweep_dir)
    by_experiment: dict[str, list[dict]] = {}
    for run in runs:
        by_experiment.setdefault(run["metrics"]["experiment"], []).append(run)
    figure, axes = plt.subplots(2, 2, figsize=(10.0, 7.5))

    # E2: Schatten-1 change vs data length at the smallest epsilon.
    axis = axes[0, 0]
    e2 = by_experiment["E2_encoding_scaling"]
    lengths = np.array(e2[0]["metrics"]["lengths"])
    for encoding, marker in (("angle", "o"), ("dense", "s"), ("amplitude", "^")):
        curves = np.array(
            [r["metrics"]["mean_one_norm_distance"][encoding][0] for r in e2]
        )
        axis.loglog(lengths, curves.mean(0), marker + "-", ms=3, label=encoding)
    axis.set_xlabel("data length N")
    axis.set_ylabel("||psi(x) - psi(x')||_1 (eps = 1e-3)")
    axis.set_title("E2 (Eqs. 8-10): encoding sensitivity")
    axis.legend(fontsize=7)

    # E4: empirical probability vs Thm. 2 bound by depth (delta = 0.1).
    axis = axes[0, 1]
    e4 = by_experiment["E4_theorem2_check"]
    depths = sorted({row["depth"] for row in e4[0]["metrics"]["rows"]})
    for key, style, label in (
        ("empirical_probability_mean", "o-", "empirical Pr(|dy| >= delta)"),
        ("bound_mean", "s--", "Thm. 2 bound"),
        ("otoc_real_mean", "^:", "OTOC Re part"),
    ):
        values = [
            np.mean(
                [
                    row[key]
                    for run in e4
                    for row in run["metrics"]["rows"]
                    if row["depth"] == depth and row["delta"] == 0.1
                ]
            )
            for depth in depths
        ]
        axis.plot(depths, values, style, ms=3, label=label)
    axis.set_xlabel("HEA depth (attack on the last qubit, n = 8)")
    axis.set_title("E4 (Thm. 2), delta = 0.1")
    axis.legend(fontsize=7)

    # E5: D vs Thm. 3 bounds.
    axis = axes[1, 0]
    for run in by_experiment["E5_theorem3_check"]:
        n_qubits = run["metrics"]["n_qubits"]
        marker = "o" if n_qubits == 4 else "s"
        for row in run["metrics"]["rows"]:
            axis.scatter(row["lower_bound"], row["D"], s=8, marker=marker, color="C0")
            axis.scatter(row["upper_bound"], row["D"], s=8, marker=marker, color="C1")
    axis.plot([0, 1], [0, 1], "k-", lw=0.8)
    axis.set_xlabel("bound value (blue: lower, orange: upper)")
    axis.set_ylabel("D (best product attack)")
    axis.set_title("E5 (Thm. 3): lower <= D <= upper")

    # E6: no-spoof rate vs 2^-n.
    axis = axes[1, 1]
    if failure_rate_sweep_dir is not None:
        sizes, rates, counts = [], [], []
        for run in completed_runs(failure_rate_sweep_dir):
            tries = run["metrics"]["results"]["clifford"]["tries_to_first_exact_spoof"]
            sizes.append(run["metrics"]["n_qubits"])
            rates.append(np.mean([t < 0 for t in tries]))
            counts.append(len(tries))
        order = np.argsort(sizes)
        sizes = np.array(sizes)[order]
        rates = np.array(rates)[order]
        counts = np.array(counts)[order]
        errors = np.sqrt(np.maximum(rates * (1 - rates), 1e-12) / counts)
        axis.errorbar(
            sizes, rates, errors, fmt="o", capsize=3, label="measured (Clifford)"
        )
        grid = np.linspace(sizes.min(), sizes.max(), 50)
        axis.semilogy(
            grid, (2**grid - 1) / (4**grid - 1), "k--", label="(2^n - 1)/(4^n - 1)"
        )
        axis.semilogy(grid, 2.0 ** (-(2.0**grid)), "r:", label="paper bound 2^(-2^n)")
        axis.set_ylim(1e-6, 0.3)
        axis.set_xlabel("n")
        axis.set_ylabel("fraction with no {I,Y}^n spoof")
        axis.set_title("E6 (Cor. 4 appendix)")
        axis.legend(fontsize=7)
    figure.suptitle(f"Analytic checks ({scope})", fontsize=10)
    figure.tight_layout()
    sweeps = [green_sweep_dir] + (
        [failure_rate_sweep_dir] if failure_rate_sweep_dir else []
    )
    return save_figure(figure, "theorem_checks", sweeps)


def plot_photonic_merlin(
    photonic_sweep_dir: Path, qubit_e9_sweep_dir: Path, scope: str
) -> list[Path]:
    """Phase 04 MerLin adaptation: E11 attack readings and E13 LOE vs mesh depth.

    The qubit E9 curves (Fig. 2c reproduction) are drawn in grey for the same
    numbers of qubits, so the photonic and qubit classifiers can be compared.
    """
    runs = completed_runs(photonic_sweep_dir)
    e11 = sorted(
        (r for r in runs if r["metrics"]["experiment"].startswith("E11")),
        key=lambda r: r["metrics"]["n_qubits"],
    )
    e13 = sorted(
        (r for r in runs if r["metrics"]["experiment"].startswith("E13")),
        key=lambda r: r["metrics"]["n_qubits"],
    )
    qubit_runs = {
        r["metrics"]["n_qubits"]: r["metrics"]
        for r in completed_runs(qubit_e9_sweep_dir)
    }
    figure, axes = plt.subplots(1, 3, figsize=(15.0, 4.2))
    colors = plt.get_cmap("viridis")
    for index, run in enumerate(e11):
        metrics = run["metrics"]
        n = metrics["n_qubits"]
        color = colors(index / max(1, len(e11) - 1))
        axes[0].errorbar(
            metrics["depths"],
            metrics["success"]["mean"],
            metrics["success"]["std"],
            fmt="o-",
            ms=3,
            capsize=2,
            color=color,
            label=f"photonic, {n} photons",
        )
        axes[0].plot(
            metrics["depths"],
            metrics["random_perturbation_success"]["mean"],
            ":",
            color=color,
            lw=0.8,
        )
        axes[1].plot(
            metrics["depths"],
            metrics["flip_probability"]["mean"],
            "o-",
            ms=3,
            color=color,
            label=f"{n} photons",
        )
    if 6 in qubit_runs:
        qubit = qubit_runs[6]
        axes[0].plot(
            qubit["depths"],
            qubit["success"]["mean"],
            "s--",
            ms=3,
            color="0.5",
            label="qubit brickwork, n = 6 (E9)",
        )
    axes[0].axhline(0.5, color="0.6", lw=0.8)
    axes[0].set_xlabel("depth (mesh layers / brickwork layers)")
    axes[0].set_ylabel("sign-flip success (test)")
    axes[0].set_title("E11: product adversaries vs random meshes (Fig. 2c analogue)")
    axes[0].legend(fontsize=7)
    axes[1].axhline(0.5, color="0.6", lw=0.8)
    axes[1].set_xlabel("mesh depth")
    axes[1].set_ylabel("flip probability (test)")
    axes[1].set_title("E11: probability of measuring the flipped label")
    axes[1].legend(fontsize=7)
    for index, run in enumerate(e13):
        metrics = run["metrics"]
        n = metrics["n_qubits"]
        color = plt.get_cmap("plasma")(index / max(1, len(e13) - 1) * 0.8)
        axes[2].errorbar(
            metrics["depths"],
            metrics["w_univ_s2_bits"]["mean"],
            metrics["w_univ_s2_bits"]["std"],
            fmt="o-",
            ms=3,
            capsize=2,
            color=color,
            label=f"W_univ, {n} photons",
        )
        axes[2].axhline(
            metrics["local_operator_baseline_bits"]["S2"], color=color, ls=":", lw=0.8
        )
        axes[2].axhline(
            metrics["haar_sector_reference_s2_bits"]["mean"],
            color=color,
            ls="--",
            lw=0.8,
        )
    axes[2].set_xlabel("mesh depth")
    axes[2].set_ylabel("half-cut S2 (bits)")
    axes[2].set_title("E13: LOE of the photonic universal attack")
    axes[2].legend(fontsize=7)
    figure.tight_layout()
    _scope_note(
        axes[0],
        f"{scope}; MerLin adaptation, not the paper's model. Error bars = std over "
        "meshes; dotted (left) = Haar-random product perturbation; right: dotted = "
        "local-operator baseline on the photon sector, dashed = Haar unitary on the sector.",
    )
    return save_figure(figure, "photonic_merlin_adaptation", [photonic_sweep_dir])


def plot_fair_comparison(
    comparison: dict[str, Any], out_path: Path, scope: str
) -> Path:
    """Phase 05: matched input-space attack success vs depth for every family.

    Reads the ``comparison.json`` written by ``utils/compare_fair_baseline.py``
    (rows aggregated over classifier seeds). One panel per number of features
    shows S_univ (mean +- std over seeds) of the quantum classifier, the
    parameter-matched classical models and, at n = 6, the MerLin mesh with its
    own matched classical models; dotted lines are random shifts. The last
    panel shows the targeted (weak, L_inf) flip fraction at the largest depth.
    """
    rows = comparison["rows"]
    n_values = sorted({row["n_features"] for row in rows if row["system"] == "Q"})
    figure, axes = plt.subplots(
        1, len(n_values) + 1, figsize=(4.3 * (len(n_values) + 1), 4.2)
    )
    styles = {
        ("Q", "quantum"): ("qubit brickwork (Q)", "C0", "o-"),
        ("C", "logistic"): ("logistic (C)", "C1", "s--"),
        ("C", "mlp"): ("MLP, params = Q (C)", "C2", "^--"),
        ("P", "photonic"): ("MerLin mesh (P, adaptation)", "C3", "D-"),
        ("C-P", "logistic"): ("logistic (C-P)", "C1", "s:"),
        ("C-P", "mlp"): ("MLP, params = P (C-P)", "C4", "v:"),
    }

    def series(system, model, n_features):
        selected = sorted(
            (
                row
                for row in rows
                if row["system"] == system
                and row["model"] == model
                and row["n_features"] == n_features
            ),
            key=lambda row: row["depth"],
        )
        return selected

    for axis, n_features in zip(axes, n_values):
        for (system, model), (label, color, fmt) in styles.items():
            if system == "C-P" and model == "logistic":
                continue  # identical to the C logistic model at the same n
            selected = series(system, model, n_features)
            if not selected:
                continue
            depths = [row["depth"] for row in selected]
            axis.errorbar(
                depths,
                [row["s_univ_mean"] for row in selected],
                [row["s_univ_std"] for row in selected],
                fmt=fmt,
                # Q is drawn larger and hollow so it stays visible under P.
                ms=7 if system == "Q" else 4,
                mfc="none" if system == "Q" else color,
                capsize=2,
                color=color,
                label=label,
            )
            if system in {"Q", "P"}:
                axis.plot(
                    depths,
                    [row["random_shift_mean"] for row in selected],
                    ":",
                    color=color,
                    lw=0.9,
                    label=f"random shift on {system}",
                )
        axis.axvline(2 * n_features, color="0.7", lw=0.8, ls="--")
        axis.set_xscale("log")
        all_depths = sorted({row["depth"] for row in rows})
        axis.set_xticks(all_depths, [str(depth) for depth in all_depths])
        axis.minorticks_off()
        axis.set_ylim(-0.02, 1.05)
        axis.set_xlabel("depth (layers)")
        axis.set_title(f"n = {n_features} features")
        axis.grid(alpha=0.3)
    axes[0].set_ylabel(
        "S_univ: test sign-flip success of the\nstrongest universal input shift"
    )
    axes[0].legend(fontsize=7, loc="lower left")

    target_axis = axes[-1]
    n_targeted = n_values[0]
    for (system, model), (label, color, fmt) in styles.items():
        selected = series(system, model, n_targeted)
        if not selected or (system == "C-P" and model == "logistic"):
            continue
        deepest = selected[-1]
        epsilons = list(deepest["targeted_mean"])
        target_axis.plot(
            [float(epsilon) for epsilon in epsilons],
            [deepest["targeted_mean"][epsilon] for epsilon in epsilons],
            fmt,
            ms=4,
            color=color,
            label=f"{label}, depth {deepest['depth']}",
        )
    target_axis.set_xscale("log")
    target_axis.set_xticks(
        [float(epsilon) for epsilon in epsilons], [str(epsilon) for epsilon in epsilons]
    )
    target_axis.minorticks_off()
    target_axis.set_ylim(-0.02, 1.05)
    target_axis.set_xlabel("per-input L_inf budget eps (radians)")
    target_axis.set_ylabel("fraction of test inputs flipped")
    target_axis.set_title(f"targeted PGD, n = {n_targeted}")
    target_axis.grid(alpha=0.3)
    target_axis.legend(fontsize=7, loc="upper left")
    figure.suptitle(
        "Phase 05 fair comparison: same input-space attacks on every classifier "
        f"(MNIST 0/1). Scope: {scope}",
        fontsize=10,
    )
    figure.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=150)
    plt.close(figure)
    return out_path
