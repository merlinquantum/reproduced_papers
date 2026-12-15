"""Figures for every experiment, drawn from a run's ``metrics.json``.

Each ``plot_*`` takes the parsed metrics and returns a matplotlib figure; the
``utils/plot_*.py`` scripts load a run directory and save the figure both in the
run directory and in ``results/``. Every figure carries its result-scope label
(``substitute-data (V4)``, plus ``preliminary`` for smoke/reduced runs) and the
paper's reported values as black reference markers.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Categorical slots in fixed order (dataviz reference palette, light mode).
SERIES = [
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#6a4ce2",
    "#008a17",
    "#ee7fac",
    "#ec4647",
]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
PAPER = "#1a1a1a"
FLOOR = "#9c9c9c"
TEXT_SECONDARY = "#6b6b6b"

KERNEL_ORDER = ["gaussian", "dirichlet", "ntk_depth1", "ntk_depth2", "ntk_depth3"]
KERNEL_LABEL = {
    "gaussian": "Gaussian",
    "dirichlet": "Dirichlet",
    "ntk_depth1": "NTK (depth 1)",
    "ntk_depth2": "NTK (depth 2)",
    "ntk_depth3": "NTK (depth 3)",
}

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#b0b0b0",
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6,
        "lines.linewidth": 2,
        "lines.markersize": 5,
        "legend.frameon": False,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def load_metrics(run_dir: Path) -> dict:
    return json.loads((Path(run_dir) / "metrics.json").read_text())


def scope_label(metrics: dict) -> str:
    variant = str(metrics.get("variant") or "")
    label = "substitute-data (V4, simulated noise model)"
    if "reduced" in variant or "smoke" in variant:
        label = "preliminary, reduced settings · " + label
    return f"{label} · run variant: {variant}"


def _caption(fig, metrics: dict) -> None:
    fig.text(
        0.0,
        -0.02,
        scope_label(metrics),
        ha="left",
        va="top",
        fontsize=7,
        color=TEXT_SECONDARY,
    )


def _kernels_in(mapping: dict) -> list[str]:
    return [k for k in KERNEL_ORDER if k in mapping] + [
        k for k in mapping if k not in KERNEL_ORDER
    ]


def _style(index: int) -> dict:
    return {
        "color": SERIES[index % len(SERIES)],
        "marker": MARKERS[index % len(MARKERS)],
    }


def save(fig, name: str, run_dir: Path, results_dir: Path) -> list[Path]:
    paths = []
    for folder in (Path(run_dir) / "figures", Path(results_dir)):
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{name}.png"
        fig.savefig(path)
        paths.append(path)
    plt.close(fig)
    return paths


# ------------------------------------------------------------------ regression
def plot_learning_curve(metrics: dict):
    """E1 (Fig. 2d): test RMSE vs N per kernel, one panel per training-label source."""
    curves = metrics["aggregate"]["learning_curve_test_rmse"]
    sources = [s for s in ("mitigated", "raw", "exact") if s in curves]
    titles = {
        "mitigated": "Mitigated noisy labels",
        "raw": "Raw noisy labels",
        "exact": "Exact (ED) labels · ceiling",
    }
    fig, axes = plt.subplots(
        1, len(sources), figsize=(3.4 * len(sources), 3.0), sharey=True, squeeze=False
    )
    floor = metrics["aggregate"]["mean_predictor_test_rmse"]["mean"]
    for ax, source in zip(axes[0], sources, strict=True):
        for i, kernel in enumerate(_kernels_in(curves[source])):
            by_n = curves[source][kernel]
            ns = sorted(by_n, key=int)
            mean = np.array([by_n[n]["mean"] for n in ns])
            std = np.array([by_n[n]["std"] for n in ns])
            x = np.array([int(n) for n in ns])
            style = _style(i)
            ax.plot(x, mean, label=KERNEL_LABEL.get(kernel, kernel), **style)
            ax.fill_between(
                x, mean - std, mean + std, color=style["color"], alpha=0.15, linewidth=0
            )
        ax.axhline(floor, color=FLOOR, linestyle="--", linewidth=1.2)
        ax.text(
            ax.get_xlim()[0],
            floor,
            " mean predictor",
            va="bottom",
            fontsize=7,
            color=TEXT_SECONDARY,
        )
        if (
            source == "mitigated"
            and max(int(n) for n in curves[source][_kernels_in(curves[source])[0]])
            >= 200
        ):
            ax.plot(
                [200],
                [0.022],
                marker="*",
                markersize=10,
                color=PAPER,
                linestyle="none",
                label="Paper Fig. 2d (Gauss/NTK ≈0.022)",
            )
            ax.plot(
                [200],
                [0.040],
                marker="x",
                markersize=7,
                color=PAPER,
                linestyle="none",
                label="Paper Fig. 2d (Dirichlet ≈0.040)",
            )
        ax.set_title(titles[source])
        ax.set_xlabel("Training points N")
    axes[0, 0].set_ylabel("Test RMSE vs ED (mean ± std over seeds)")
    axes[0, 0].legend(fontsize=7, loc="upper right")
    fig.suptitle(
        "E1 · KRR test RMSE vs number of training points", x=0.0, ha="left", fontsize=10
    )
    fig.tight_layout()
    _caption(fig, metrics)
    return fig


def plot_lambda_sweep(metrics: dict):
    """E3 (Fig. S8): test RMSE vs ridge lambda at the largest N."""
    per_seed = [s["lambda_sweep"] for s in metrics["per_seed"]]
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    for i, kernel in enumerate(_kernels_in(per_seed[0])):
        ridges = sorted(per_seed[0][kernel], key=float)
        values = np.array(
            [[s[kernel][r]["test_rmse"] for r in ridges] for s in per_seed]
        )
        x = np.array([float(r) for r in ridges])
        style = _style(i)
        ax.plot(x, values.mean(0), label=KERNEL_LABEL.get(kernel, kernel), **style)
        if len(values) > 1:
            ax.fill_between(
                x,
                values.mean(0) - values.std(0, ddof=1),
                values.mean(0) + values.std(0, ddof=1),
                color=style["color"],
                alpha=0.15,
                linewidth=0,
            )
    ax.plot(
        [0.05, 8],
        [0.0183, 0.038],
        marker="*",
        markersize=9,
        color=PAPER,
        linestyle="none",
        label="Paper Fig. S8 (min ≈0.0183; λ=8 ≈0.038)",
    )
    ax.set_xscale("log")
    ax.set_xlabel("Ridge λ")
    ax.set_ylabel("Test RMSE vs ED")
    ax.set_title(
        "E3 · Test RMSE vs ridge λ (mitigated labels, largest N)",
        loc="left",
        fontsize=10,
    )
    ax.legend(fontsize=7)
    fig.tight_layout()
    _caption(fig, metrics)
    return fig


def plot_ssh_transfer(metrics: dict):
    """E2 (Fig. 2e-g): RMSE and edge correlation on SSH chains."""
    runs = [s["ssh_transfer"] for s in metrics["per_seed"]]
    inter = np.array(runs[0]["inter"])
    source = (
        "mitigated"
        if "mitigated" in runs[0]
        else next(k for k in runs[0] if isinstance(runs[0][k], dict))
    )
    fig, (ax_rmse, ax_edge) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for i, kernel in enumerate(_kernels_in(runs[0][source])):
        style = _style(i)
        rmse = np.array([r[source][kernel]["rmse"] for r in runs])
        edge = np.array([r[source][kernel]["edge_predicted"] for r in runs])
        ax_rmse.plot(
            inter, rmse.mean(0), label=KERNEL_LABEL.get(kernel, kernel), **style
        )
        ax_edge.plot(
            inter, edge.mean(0), label=KERNEL_LABEL.get(kernel, kernel), **style
        )
    ax_edge.plot(
        inter,
        runs[0]["edge_exact"],
        color=PAPER,
        linestyle="--",
        linewidth=1.4,
        label="Exact (ED)",
    )
    ax_rmse.axhspan(
        0.007,
        0.014,
        color=FLOOR,
        alpha=0.18,
        linewidth=0,
        label="Paper Gauss/NTK range",
    )
    ax_rmse.set_xlabel("Inter-cell hopping w (v = 1)")
    ax_rmse.set_ylabel("RMSE vs ED")
    ax_rmse.set_title(f"SSH correlation RMSE ({source} labels)", loc="left", fontsize=9)
    ax_edge.set_xlabel("Inter-cell hopping w (v = 1)")
    ax_edge.set_ylabel("Edge correlation ⟨a₁†a₁₂⟩")
    ax_edge.set_title("Edge correlation", loc="left", fontsize=9)
    ax_rmse.legend(fontsize=7)
    ax_edge.legend(fontsize=7)
    fig.suptitle(
        "E2 · Transfer of N-max regression models to SSH chains",
        x=0.0,
        ha="left",
        fontsize=10,
    )
    fig.tight_layout()
    _caption(fig, metrics)
    return fig


# ------------------------------------------------------------ SPT classification
SPT_METHODS = [
    ("shadow_normalized_inductive", "Shadow kernel (normalized) · primary"),
    ("shadow_raw_inductive", "Shadow kernel (raw)"),
    ("shadow_normalized_transductive", "Shadow kernel (transductive PCA)"),
    ("pauli_linear", "Local Pauli · linear SVM"),
    ("pauli_rbf", "Local Pauli · RBF SVM"),
    ("sop_threshold", "String order · threshold"),
]
CASE_ORDER = ["z2z2", "trs", "none"]
CASE_LABEL = {"z2z2": "ℤ2×ℤ2", "trs": "TRS", "none": "No symmetry"}
PAPER_E6 = {"z2z2": 0.0, "trs": 0.01, "none": 0.37}


def plot_spt_errors(metrics: dict):
    """E6 (Fig. 3f): test error per symmetry case and method."""
    agg = metrics["aggregate_error"]
    cases = [c for c in CASE_ORDER if c in agg]
    methods = [
        (i, k, label) for i, (k, label) in enumerate(SPT_METHODS) if k in agg[cases[0]]
    ]
    width = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for slot, (i, key, label) in enumerate(methods):
        x = np.arange(len(cases)) + (slot - (len(methods) - 1) / 2) * width
        means = [agg[c][key]["mean"] for c in cases]
        stds = [agg[c][key]["std"] for c in cases]
        ax.bar(
            x,
            means,
            width * 0.9,
            color=SERIES[i],
            label=label,
            edgecolor="white",
            linewidth=0.5,
        )
        ax.errorbar(
            x, means, yerr=stds, fmt="none", ecolor="#555555", elinewidth=0.8, capsize=2
        )
    ax.plot(
        np.arange(len(cases)),
        [PAPER_E6[c] for c in cases],
        marker="*",
        markersize=11,
        color=PAPER,
        linestyle="none",
        label="Paper (shadow kernel)",
    )
    ax.axhline(0.5, color=FLOOR, linestyle=":", linewidth=1)
    ax.text(
        len(cases) - 0.5,
        0.5,
        "chance",
        fontsize=7,
        color=TEXT_SECONDARY,
        va="bottom",
        ha="right",
    )
    ax.set_xticks(np.arange(len(cases)), [CASE_LABEL.get(c, c) for c in cases])
    ax.set_ylabel("Test classification error\n(mean ± std over instances)")
    ax.set_ylim(0, 0.75)
    ax.set_title(
        "E6 · SPT vs trivial classification error by symmetry", loc="left", fontsize=10
    )
    ax.legend(fontsize=7, ncol=2, loc="upper left")
    fig.tight_layout()
    _caption(fig, metrics)
    return fig


def plot_spt_projection(metrics: dict, instance: int = 0):
    """E6 (Fig. 3d,e): kernel-PCA plane of one instance, per case."""
    cases = [c for c in CASE_ORDER if c in metrics["per_instance"]]
    fig, axes = plt.subplots(
        1, len(cases), figsize=(3.0 * len(cases), 2.9), squeeze=False
    )
    for ax, case in zip(axes[0], cases, strict=True):
        proj = metrics["per_instance"][case][instance]["projection"]
        for split, marker, alpha in (("train", "o", 0.45), ("test", "D", 1.0)):
            points = np.array(proj[split])
            labels = np.array(proj[f"{split}_labels"])
            for label, name, color in (
                (1, "SPT", SERIES[0]),
                (0, "Trivial", SERIES[1]),
            ):
                sel = labels == label
                ax.scatter(
                    points[sel, 0],
                    points[sel, 1],
                    s=22,
                    marker=marker,
                    color=color,
                    alpha=alpha,
                    edgecolor="white",
                    linewidth=0.6,
                    label=f"{name} ({split})",
                )
        ax.set_title(CASE_LABEL.get(case, case), loc="left", fontsize=9)
        ax.set_xlabel("PC1")
    axes[0, 0].set_ylabel("PC2")
    axes[0, 0].legend(fontsize=6.5)
    fig.suptitle(
        f"E6 · Kernel-PCA projection of shadow data (instance {instance})",
        x=0.0,
        ha="left",
        fontsize=10,
    )
    fig.tight_layout()
    _caption(fig, metrics)
    return fig


def plot_string_order(metrics: dict, case: str = "z2z2"):
    """E5 (Fig. 3c): noisy string order vs length, SPT and trivial."""
    sop = metrics["string_order"][case]
    lengths = np.array(sop["lengths"])
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for i, (key, name) in enumerate((("spt", "SPT"), ("trivial", "Trivial"))):
        mean = np.array([s["mean"] for s in sop[key]])
        std = np.array([s["std"] for s in sop[key]])
        ax.errorbar(
            lengths + (i - 0.5) * 0.3,
            mean,
            yerr=std,
            label=name,
            capsize=2,
            linewidth=1.5,
            **_style(i),
        )
    ax.axhline(0, color=PAPER, linewidth=0.8)
    ax.set_xlabel("String length (sites)")
    ax.set_ylabel("⟨S_ab⟩ (mean ± std over sampled strings)")
    ax.set_title(
        f"E5 · String order parameter, {CASE_LABEL.get(case, case)} gates",
        loc="left",
        fontsize=10,
    )
    ax.text(
        0.98,
        0.95,
        "Paper: ≈0 for both phases",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7,
        color=TEXT_SECONDARY,
    )
    ax.legend(fontsize=7, loc="center right")
    fig.tight_layout()
    _caption(fig, metrics)
    return fig


# ---------------------------------------------------------------- cluster Ising
def plot_cluster_ising(metrics: dict, repeat: int = 0):
    """E7 (Fig. 3g): predicted phase over the (h1, h2) test points."""
    points = np.array(metrics["points"])
    labels = np.array(metrics["labels"])
    predictions = np.array(metrics["per_repeat"][repeat]["predictions"])
    success = metrics["aggregate"]["shadow_success"]
    fig, (ax, ax_rep) = plt.subplots(
        1, 2, figsize=(7.0, 3.0), gridspec_kw={"width_ratios": [1.4, 1]}
    )
    for label, name, color in (
        (1, "SPT (string order)", SERIES[0]),
        (0, "Trivial", SERIES[1]),
    ):
        sel = labels == label
        ax.scatter(
            points[sel, 0],
            points[sel, 1],
            s=30,
            color=color,
            edgecolor="white",
            linewidth=0.6,
            label=name,
        )
    wrong = predictions != labels
    ax.scatter(
        points[wrong, 0],
        points[wrong, 1],
        s=70,
        facecolor="none",
        edgecolor=PAPER,
        linewidth=1.2,
        label="misclassified",
    )
    ax.set_xlabel("h₁")
    ax.set_ylabel("h₂")
    ax.set_title(
        f"Test states, repeat {repeat}: {int((~wrong).sum())}/{len(labels)} correct",
        loc="left",
        fontsize=9,
    )
    ax.legend(fontsize=7)
    shadow = [r["shadow_success"] for r in metrics["per_repeat"]]
    pauli = [r["pauli_linear_success"] for r in metrics["per_repeat"]]
    reps = np.arange(len(shadow))
    ax_rep.plot(reps, shadow, label="Shadow kernel", **_style(0))
    ax_rep.plot(reps, pauli, label="Local Pauli · linear", **_style(1))
    ax_rep.axhline(
        0.945, color=PAPER, linestyle="--", linewidth=1.2, label="Paper mean 0.945"
    )
    ax_rep.set_ylim(0, 1.05)
    ax_rep.set_xticks(reps)
    ax_rep.set_xlabel("Repeat (fresh shadows)")
    ax_rep.set_ylabel("Success probability")
    ax_rep.set_title(
        f"Mean {success['mean']:.3f} ± {success['std']:.3f}", loc="left", fontsize=9
    )
    ax_rep.legend(fontsize=7, loc="lower right")
    fig.suptitle(
        "E7 · ℤ2×ℤ2 classifier applied to cluster-Ising ground states",
        x=0.0,
        ha="left",
        fontsize=10,
    )
    fig.tight_layout()
    _caption(fig, metrics)
    return fig


# ------------------------------------------------------------------ topological
def plot_topological(metrics: dict):
    """E8/E9 (Fig. 4c,d): PC1 separation vs trivial-circuit depth."""
    agg = metrics["aggregate"]
    variant = next(iter(agg["topological"]))
    depths = sorted(agg["topological"][variant], key=int)
    x = np.array([int(d) for d in depths])
    fig, (ax_auc, ax_strip) = plt.subplots(1, 2, figsize=(7.4, 3.0))
    for i, (positive, name) in enumerate(
        (
            ("topological", "Surface code vs trivial (E8)"),
            ("control", "Control vs trivial (E9)"),
        )
    ):
        mean = np.array([agg[positive][variant][d]["auc"]["mean"] for d in depths])
        std = np.array([agg[positive][variant][d]["auc"]["std"] for d in depths])
        ax_auc.errorbar(x, mean, yerr=std, label=name, capsize=2, **_style(i))
    ax_auc.axhline(0.5, color=FLOOR, linestyle=":", linewidth=1)
    ax_auc.set_ylim(0.4, 1.02)
    ax_auc.set_xlabel("Trivial-circuit depth d_LU")
    ax_auc.set_ylabel("PC1 separation AUC (mean ± std)")
    ax_auc.set_title("Separation along PC1", loc="left", fontsize=9)
    ax_auc.legend(fontsize=7)
    seed0 = metrics["per_seed"][0]["topological"][variant]
    for j, d in enumerate(depths):
        pc1 = np.array(seed0[d]["pc1"])
        labels = np.array(seed0[d]["labels"])
        sign = 1.0 if pc1[labels == 1].mean() >= pc1[labels == 0].mean() else -1.0
        jitter = np.random.default_rng(j).uniform(-0.15, 0.15, len(pc1))
        for label, name, color, offset in (
            (1, "Surface code", SERIES[0], -0.18),
            (0, "Trivial", SERIES[1], 0.18),
        ):
            sel = labels == label
            ax_strip.scatter(
                np.full(sel.sum(), j) + offset + jitter[sel] * 0.5,
                sign * pc1[sel],
                s=10,
                color=color,
                alpha=0.8,
                label=name if j == 0 else None,
            )
    ax_strip.set_xticks(range(len(depths)), depths)
    ax_strip.set_xlabel("Trivial-circuit depth d_LU")
    ax_strip.set_ylabel("PC1 (sign aligned, seed 0)")
    ax_strip.set_title("PC1 values, topological vs trivial", loc="left", fontsize=9)
    ax_strip.legend(fontsize=7)
    fig.suptitle(
        f"E8/E9 · Unsupervised kernel PCA ({variant.replace('_', ' ')})",
        x=0.0,
        ha="left",
        fontsize=10,
    )
    fig.text(
        0.0,
        1.02,
        "Paper: clean gap at d_LU = 0, fading beyond d_LU ≈ 2; control never separates.",
        fontsize=7,
        color=TEXT_SECONDARY,
    )
    fig.tight_layout()
    _caption(fig, metrics)
    return fig


# ------------------------------------------------------------------------ Renyi
def plot_renyi(metrics: dict):
    """E10 (Fig. 5b): classification error of Renyi-2 classifiers vs TEE."""
    agg = metrics["aggregate_error"]
    bars = [
        ("ml_raw", "ML (raw training)", 0.058),
        ("ml_mem", "ML (MEM training)", 0.041),
        ("ml_exact", "ML (exact training)", None),
        ("ml_paper_weights", "Paper's printed ML weights", None),
        ("tee_paper_weights", "Rényi-2 TEE", 0.32),
    ]
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    for i, (key, _label, paper) in enumerate(bars):
        ax.bar(i, agg[key]["mean"], 0.65, color=SERIES[i], edgecolor="white")
        ax.errorbar(
            i,
            agg[key]["mean"],
            yerr=agg[key]["std"],
            fmt="none",
            ecolor="#555555",
            capsize=3,
            elinewidth=0.8,
        )
        ax.text(
            i,
            max(agg[key]["mean"] + agg[key]["std"], paper or 0) + 0.03,
            f"{agg[key]['mean']:.3f}",
            ha="center",
            fontsize=7,
        )
        if paper is not None:
            ax.plot(
                i,
                paper,
                marker="*",
                markersize=11,
                color=PAPER,
                linestyle="none",
                label="Paper" if key == "ml_raw" else None,
            )
    ax.axhline(0.5, color=FLOOR, linestyle=":", linewidth=1)
    ax.set_xticks(range(len(bars)), [b[1] for b in bars], rotation=18, ha="right")
    ax.set_ylabel("Test error (mean ± std over seeds)")
    ax.set_ylim(0, 0.7)
    ax.set_title(
        "E10 · Rényi-2 entropy classifiers vs topological entanglement entropy",
        loc="left",
        fontsize=10,
    )
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    _caption(fig, metrics)
    return fig


FIGURES = {
    "regression": [
        ("learning_curve", plot_learning_curve),
        ("lambda_sweep", plot_lambda_sweep),
        ("ssh_transfer", plot_ssh_transfer),
    ],
    "spt_classification": [
        ("spt_errors", plot_spt_errors),
        ("spt_projection", plot_spt_projection),
        ("string_order", plot_string_order),
    ],
    "cluster_ising": [("cluster_ising", plot_cluster_ising)],
    "topological": [("topological", plot_topological)],
    "renyi": [("renyi", plot_renyi)],
}
REQUIRED_KEYS = {
    "learning_curve": lambda m: "learning_curve_test_rmse" in m.get("aggregate", {}),
    "lambda_sweep": lambda m: "lambda_sweep" in m["per_seed"][0],
    "ssh_transfer": lambda m: "ssh_transfer" in m["per_seed"][0],
}


def plot_run(run_dir: Path, results_dir: Path) -> list[Path]:
    """Draw every figure available for the run; return saved paths."""
    metrics = load_metrics(run_dir)
    variant = metrics.get("variant") or metrics["experiment"]
    saved = []
    for name, function in FIGURES.get(metrics["experiment"], []):
        if name in REQUIRED_KEYS and not REQUIRED_KEYS[name](metrics):
            continue
        saved += save(function(metrics), f"{variant}_{name}", run_dir, results_dir)
    return saved


# ------------------------------------------------------- paper comparison
# Headline numbers reported by the paper (LOG.md Experiment Inventory).
# (panel, experiment, label, paper value, kind) where kind marks a value read off
# a figure ("figure") or printed in the text ("text"); "qualitative" means the
# paper only shows a picture, and the target drawn is the qualitative statement.
PAPER_TARGETS = [
    ("rmse", "E1", "Gaussian, largest N (paper N=200)", 0.022, "figure"),
    ("rmse", "E1", "NTK (depth 2), largest N (paper N=200)", 0.022, "figure"),
    ("rmse", "E1", "Dirichlet, largest N (paper N=200)", 0.040, "figure"),
    ("rmse", "E3", "Gaussian, best λ", 0.0183, "figure"),
    ("rmse", "E2", "Gaussian, SSH mean", 0.0105, "figure"),
    ("error", "E6", "ℤ2×ℤ2", 0.0, "figure"),
    ("error", "E6", "TRS", 0.01, "figure"),
    ("error", "E6", "No symmetry", 0.37, "figure"),
    ("error", "E10", "Rényi-2 ML (raw)", 0.058, "text"),
    ("error", "E10", "Rényi-2 ML (MEM)", 0.041, "text"),
    ("error", "E10", "Rényi-2 TEE", 0.32, "figure"),
    ("score", "E7", "Cluster-Ising success", 0.945, "text"),
    ("score", "E8", "Surface code AUC, d_LU=0", 1.0, "qualitative"),
    ("score", "E9", "Control AUC, d_LU=0", 0.5, "qualitative"),
]
PANEL_TITLE = {
    "rmse": "Regression test RMSE (lower is better)",
    "error": "Classification error (lower is better)",
    "score": "Success probability / PC1 AUC (higher is better)",
}


def _ci(values) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    half = 1.96 * values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0.0
    return float(values.mean()), float(half)


def reproduced_values(runs: dict[str, dict]) -> dict[tuple[str, str], dict]:
    """Map (experiment, label) -> {mean, ci95, n, variant} from available run metrics."""
    out: dict[tuple[str, str], dict] = {}

    def put(exp, label, values, metrics):
        mean, half = _ci(values)
        out[(exp, label)] = {
            "mean": mean,
            "ci95": half,
            "n": len(values),
            "variant": metrics.get("variant"),
        }

    reg = runs.get("regression")
    if reg:
        seeds = reg["per_seed"]
        if "learning_curve" in seeds[0]:
            curve = [s["learning_curve"]["mitigated"] for s in seeds]
            n_max = max(curve[0]["gaussian"], key=int)
            for kernel, label in (
                ("gaussian", "Gaussian"),
                ("ntk_depth2", "NTK (depth 2)"),
                ("dirichlet", "Dirichlet"),
            ):
                if kernel in curve[0]:
                    put(
                        "E1",
                        f"{label}, largest N (paper N=200)",
                        [c[kernel][n_max]["test_rmse_mean"] for c in curve],
                        reg,
                    )
        if "lambda_sweep" in seeds[0]:
            put(
                "E3",
                "Gaussian, best λ",
                [
                    min(v["test_rmse"] for v in s["lambda_sweep"]["gaussian"].values())
                    for s in seeds
                ],
                reg,
            )
        if "ssh_transfer" in seeds[0]:
            put(
                "E2",
                "Gaussian, SSH mean",
                [
                    float(np.mean(s["ssh_transfer"]["mitigated"]["gaussian"]["rmse"]))
                    for s in seeds
                ],
                reg,
            )
    for metrics in runs.get("regression_extra", []):
        sub = reproduced_values({"regression": metrics})
        out.update({k: v for k, v in sub.items() if k not in out})
    spt = runs.get("spt_classification")
    if spt:
        for case, label in (("z2z2", "ℤ2×ℤ2"), ("trs", "TRS"), ("none", "No symmetry")):
            if case in spt["per_instance"]:
                put(
                    "E6",
                    label,
                    [
                        e["shadow_normalized_inductive"]["error"]
                        for e in spt["per_instance"][case]
                    ],
                    spt,
                )
    renyi_run = runs.get("renyi")
    if renyi_run:
        for key, label in (
            ("ml_raw", "Rényi-2 ML (raw)"),
            ("ml_mem", "Rényi-2 ML (MEM)"),
            ("tee_paper_weights", "Rényi-2 TEE"),
        ):
            put("E10", label, renyi_run["aggregate_error"][key]["values"], renyi_run)
    ci = runs.get("cluster_ising")
    if ci:
        put(
            "E7",
            "Cluster-Ising success",
            [r["shadow_success"] for r in ci["per_repeat"]],
            ci,
        )
    topo = runs.get("topological")
    if topo:
        variant = next(iter(topo["aggregate"]["topological"]))
        depth0 = min(topo["aggregate"]["topological"][variant], key=int)
        put(
            "E8",
            "Surface code AUC, d_LU=0",
            [s["topological"][variant][depth0]["auc"] for s in topo["per_seed"]],
            topo,
        )
        put(
            "E9",
            "Control AUC, d_LU=0",
            [s["control"][variant][depth0]["auc"] for s in topo["per_seed"]],
            topo,
        )
    return out


def comparison_table(runs: dict[str, dict]) -> list[dict]:
    values = reproduced_values(runs)
    rows = []
    for panel, exp, label, paper, kind in PAPER_TARGETS:
        ours = values.get((exp, label))
        rows.append(
            {
                "panel": panel,
                "experiment": exp,
                "metric": label,
                "paper": paper,
                "paper_source": kind,
                **(
                    {
                        "reproduced_mean": ours["mean"],
                        "reproduced_ci95": ours["ci95"],
                        "n": ours["n"],
                        "run_variant": ours["variant"],
                    }
                    if ours
                    else {"reproduced_mean": None}
                ),
            }
        )
    return rows


def plot_paper_comparison(rows: list[dict], scope: str):
    """Dot plot: paper value (star) vs reproduced mean with 95% CI, one panel per metric scale."""
    panels = [
        p for p in ("rmse", "error", "score") if any(r["panel"] == p for r in rows)
    ]
    heights = [sum(r["panel"] == p for r in rows) for p in panels]
    fig, axes = plt.subplots(
        len(panels),
        1,
        figsize=(6.6, 0.42 * sum(heights) + 1.1 * len(panels)),
        gridspec_kw={"height_ratios": heights},
    )
    axes = np.atleast_1d(axes)
    for ax, panel in zip(axes, panels, strict=True):
        panel_rows = [r for r in rows if r["panel"] == panel]
        y = np.arange(len(panel_rows))[::-1]
        for yi, row in zip(y, panel_rows, strict=True):
            hollow = row["paper_source"] == "qualitative"
            ax.plot(
                row["paper"],
                yi + 0.12,
                marker="*",
                markersize=11,
                linestyle="none",
                markerfacecolor="none" if hollow else PAPER,
                markeredgecolor=PAPER,
            )
            if row["reproduced_mean"] is None:
                ax.text(
                    row["paper"],
                    yi - 0.18,
                    "  pending",
                    fontsize=7,
                    color=TEXT_SECONDARY,
                    va="center",
                )
                continue
            preliminary = "reduced" in str(row["run_variant"]) or "smoke" in str(
                row["run_variant"]
            )
            ax.errorbar(
                row["reproduced_mean"],
                yi - 0.12,
                xerr=row["reproduced_ci95"],
                fmt="o",
                color=SERIES[0],
                markerfacecolor="white" if preliminary else SERIES[0],
                capsize=2,
                elinewidth=1.2,
            )
        ax.set_yticks(
            y, [f"{r['experiment']} · {r['metric']}" for r in panel_rows], fontsize=8
        )
        ax.set_title(PANEL_TITLE[panel], loc="left", fontsize=9)
        ax.grid(axis="y", visible=False)
        lo = min(
            [r["paper"] for r in panel_rows]
            + [
                r["reproduced_mean"] - r["reproduced_ci95"]
                for r in panel_rows
                if r["reproduced_mean"] is not None
            ]
        )
        hi = max(
            [r["paper"] for r in panel_rows]
            + [
                r["reproduced_mean"] + r["reproduced_ci95"]
                for r in panel_rows
                if r["reproduced_mean"] is not None
            ]
        )
        pad = 0.08 * (hi - lo or 1)
        ax.set_xlim(lo - pad, hi + pad)
    handles = [
        plt.Line2D(
            [],
            [],
            marker="*",
            color=PAPER,
            linestyle="none",
            markersize=10,
            label="Paper",
        ),
        plt.Line2D(
            [],
            [],
            marker="*",
            color=PAPER,
            markerfacecolor="none",
            linestyle="none",
            markersize=10,
            label="Paper (qualitative claim)",
        ),
        plt.Line2D(
            [],
            [],
            marker="o",
            color=SERIES[0],
            linestyle="none",
            label="This reproduction (mean ± 95% CI)",
        ),
        plt.Line2D(
            [],
            [],
            marker="o",
            color=SERIES[0],
            markerfacecolor="white",
            linestyle="none",
            label="Reduced/smoke run (preliminary)",
        ),
    ]
    fig.suptitle(
        "Paper vs reproduction · headline metrics", x=0.01, ha="left", fontsize=11
    )
    fig.legend(
        handles=handles,
        fontsize=7.5,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.97),
        ncol=2,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    footer = "\n".join(textwrap.wrap(scope, 125))
    fig.text(0.01, 0.0, footer, ha="left", va="top", fontsize=6.5, color=TEXT_SECONDARY)
    return fig
