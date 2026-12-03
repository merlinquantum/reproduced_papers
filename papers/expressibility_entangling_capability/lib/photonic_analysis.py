"""Analysis and figures of the Phase 04 MerLin adaptation (photonic-native descriptors).

Evaluates the hypotheses H1-H6 declared in LOG.md ("Phase 4 Adaptation Plan")
before the runs, from the structured ``metrics.json`` of photonic runs. All
results are simulated with an ideal (lossless, noiseless) MerLin simulator.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from .photonic_merlin import MESH_TEMPLATES
from .plotting import (
    REFERENCE_COLOR,
    SERIES_COLORS,
    TEXT_COLOR,
    _style_axes,
    load_metrics,
    plt,
    save_figure,
)

TEMPLATE_COLORS = {
    "brick_mzi": SERIES_COLORS[0],
    "brick_bsps": SERIES_COLORS[1],
    "butterfly_mzi": SERIES_COLORS[2],
}
TEMPLATE_LABELS = {
    "brick_mzi": "brick MZI mesh",
    "brick_bsps": "brick BS-PS mesh",
    "butterfly_mzi": "butterfly MZI mesh",
}
LO_HAAR_COLOR = SERIES_COLORS[3]
FOCK_HAAR_COLOR = SERIES_COLORS[6]
METRIC_LABELS = {
    "expressibility": "Expr on the Fock state, D_KL (log scale)",
    "mode_entangling_capability": "Mode entangling capability Q_mode",
}


def load_photonic_metrics(run_dir: str | Path) -> dict:
    """Read a completed photonic run's metrics.

    Raises
    ------
    ValueError
        If the run is not COMPLETED or not a ``merlin_photonic`` run.
    """
    metrics = load_metrics(run_dir)
    if metrics.get("backend") != "merlin_photonic":
        raise ValueError(f"{run_dir} is not a merlin_photonic run")
    return metrics


def summary_index(metrics: dict) -> dict[tuple, dict]:
    """Summary entries keyed by ``(template, n_modes, n_photons, layers, n_pairs)``."""
    return {
        (e["circuit"], e["n_modes"], e["n_photons"], e["layers"], e["n_pairs"]): e
        for e in metrics["summary"]
    }


def _mean_std(entry: dict, metric: str) -> tuple[float, float]:
    return entry[f"{metric}_mean"], entry[f"{metric}_std"] or 0.0


def within_two_std(a: dict, b: dict, metric: str) -> bool:
    """``|mean_a - mean_b| <= 2 sqrt(std_a^2 + std_b^2)`` over seeds."""
    mean_a, std_a = _mean_std(a, metric)
    mean_b, std_b = _mean_std(b, metric)
    return abs(mean_a - mean_b) <= 2.0 * math.hypot(std_a, std_b)


def scope_text(metrics: dict) -> str:
    """Label for figure titles: adaptation, simulator and sample settings."""
    settings = metrics["settings"]
    pairs = sorted({entry["n_pairs"] for entry in metrics["summary"]})
    seeds = min(entry["n_seeds"] for entry in metrics["summary"])
    return (
        f"MerLin adaptation, ideal simulator, FOCK amplitudes: "
        f"{','.join(map(str, pairs))} pairs, {settings['n_bins']} bins, {seeds} seeds"
    )


def evaluate_hypotheses(metrics: dict, sample_size_metrics: dict | None = None) -> dict:
    """Evaluate H1-H5 (and H6 when ``sample_size_metrics`` is given) as declared in LOG.md.

    Parameters
    ----------
    metrics : dict
        Metrics of the p1 photonic run.
    sample_size_metrics : dict | None
        Metrics of the p2 sample-size run. Default value is None (H6 skipped).

    Returns
    -------
    dict
        Per-hypothesis evidence tables and verdicts.
    """
    index = summary_index(metrics)
    geometries = sorted({(e["n_modes"], e["n_photons"]) for e in metrics["summary"]})
    n_pairs = max(e["n_pairs"] for e in metrics["summary"])
    depths = sorted(
        {e["layers"] for e in metrics["summary"] if e["layers"] is not None}
    )
    templates = sorted(
        {e["circuit"] for e in metrics["summary"]} & set(MESH_TEMPLATES),
        key=MESH_TEMPLATES.index,
    )
    result: dict = {"n_pairs": n_pairs, "depths": depths, "geometries": geometries}

    saturation, entanglement, columns_to_reach = {}, {}, {}
    for n_modes, n_photons in geometries:
        lo = index[("lo_haar", n_modes, n_photons, None, n_pairs)]
        fock = index[("fock_haar", n_modes, n_photons, None, n_pairs)]
        phase = index.get(("phase", n_modes, n_photons, None, n_pairs))
        geometry = f"m{n_modes}_n{n_photons}"
        saturation[geometry] = {
            "fock_dimension": lo["fock_dimension"],
            "lo_haar_expr": _mean_std(lo, "expressibility"),
            "fock_haar_expr": _mean_std(fock, "expressibility"),
            "lo_haar_reaches_fock_floor": within_two_std(lo, fock, "expressibility"),
            "templates": {},
        }
        entanglement[geometry] = {
            "phase_q": None
            if phase is None
            else _mean_std(phase, "mode_entangling_capability"),
            "lo_haar_q": _mean_std(lo, "mode_entangling_capability"),
            "fock_haar_q": _mean_std(fock, "mode_entangling_capability"),
            "templates": {},
        }
        columns_to_reach[geometry] = {}
        for template in templates:
            entries = [
                index.get((template, n_modes, n_photons, L, n_pairs)) for L in depths
            ]
            if any(entry is None for entry in entries):
                continue
            if template == "butterfly_mzi" and n_modes & (n_modes - 1):
                continue
            expr = [_mean_std(e, "expressibility") for e in entries]
            q = [_mean_std(e, "mode_entangling_capability") for e in entries]
            reaches_lo = [within_two_std(e, lo, "expressibility") for e in entries]
            reaches_fock = [within_two_std(e, fock, "expressibility") for e in entries]
            q_reaches_lo = [
                within_two_std(e, lo, "mode_entangling_capability") for e in entries
            ]
            first_lo = next((L for L, ok in zip(depths, reaches_lo) if ok), None)
            saturation[geometry]["templates"][template] = {
                "expr_by_depth": dict(zip(depths, expr)),
                "reaches_lo_haar": dict(zip(depths, reaches_lo)),
                "reaches_fock_floor": dict(zip(depths, reaches_fock)),
                "n_parameters": {L: e["n_parameters"] for L, e in zip(depths, entries)},
            }
            entanglement[geometry]["templates"][template] = {
                "q_by_depth": dict(zip(depths, q)),
                "reaches_lo_haar": dict(zip(depths, q_reaches_lo)),
            }
            columns_to_reach[geometry][template] = first_lo

    result["H1_saturation"] = saturation
    result["H1_verdict"] = {
        geometry: {
            "deepest_mesh_reaches_lo_haar": {
                name: t["reaches_lo_haar"][depths[-1]]
                for name, t in data["templates"].items()
            },
            "any_mesh_reaches_fock_floor": any(
                any(t["reaches_fock_floor"].values())
                for t in data["templates"].values()
            ),
            "lo_haar_above_fock_floor": not data["lo_haar_reaches_fock_floor"],
        }
        for geometry, data in saturation.items()
    }
    result["H2_entanglement"] = entanglement
    result["H3_columns_to_reach_lo_haar_expr"] = columns_to_reach

    h4 = {}
    for geometry, data in saturation.items():
        mzi, bsps = (
            data["templates"].get("brick_mzi"),
            data["templates"].get("brick_bsps"),
        )
        if not (mzi and bsps):
            continue
        rows = []
        for L in depths:
            (m_mean, m_std), (b_mean, b_std) = (
                mzi["expr_by_depth"][L],
                bsps["expr_by_depth"][L],
            )
            rows.append(
                {
                    "layers": L,
                    "mzi": m_mean,
                    "bsps": b_mean,
                    "bsps_less_expressible": b_mean - m_mean
                    > 2.0 * math.hypot(m_std, b_std),
                }
            )
        h4[geometry] = rows
    result["H4_bsps_vs_mzi"] = h4

    interferometer_records = [
        r for r in metrics["records"] if r["circuit"] not in ("lo_haar", "fock_haar")
    ]
    deviations = [
        max(
            abs(r["one_body_purity_min"] - 1 / r["n_photons"]),
            abs(r["one_body_purity_max"] - 1 / r["n_photons"]),
        )
        for r in interferometer_records
        + [r for r in metrics["records"] if r["circuit"] == "lo_haar"]
    ]
    fock_purity = {
        f"m{e['n_modes']}_n{e['n_photons']}": e["one_body_purity_mean"]
        for e in metrics["summary"]
        if e["circuit"] == "fock_haar"
    }
    result["H5_one_body_purity"] = {
        "max_abs_deviation_from_1_over_n": float(max(deviations)),
        "invariant": bool(max(deviations) < 1e-10),
        "fock_haar_mean_purity": fock_purity,
    }

    if (8, 3) in geometries and (8, 4) in geometries:
        ranking = {}
        for metric in ("expressibility", "mode_entangling_capability"):
            points = [
                (t, L)
                for t in templates
                for L in depths
                if (t, 8, 3, L, n_pairs) in index and (t, 8, 4, L, n_pairs) in index
            ]
            a = [index[(t, 8, 3, L, n_pairs)][f"{metric}_mean"] for t, L in points]
            b = [index[(t, 8, 4, L, n_pairs)][f"{metric}_mean"] for t, L in points]
            rho, p_value = spearmanr(a, b)
            ranking[metric] = {
                "spearman_rho": float(rho),
                "p_value": float(p_value),
                "n_points": len(points),
            }
        result["ranking_m8_n3_vs_n4"] = ranking

    if sample_size_metrics is not None:
        size_index = summary_index(sample_size_metrics)
        rows = {}
        for (template, n_modes, n_photons, layers, pairs), entry in sorted(
            size_index.items(), key=lambda item: (item[0][0], item[0][4])
        ):
            rows.setdefault(f"{template}|m{n_modes}_n{n_photons}|L{layers}", []).append(
                {
                    "n_pairs": pairs,
                    "expr": _mean_std(entry, "expressibility"),
                    "q_mode": _mean_std(entry, "mode_entangling_capability"),
                }
            )
        result["H6_sample_size"] = {
            name: {
                "rows": series,
                "expr_decreases_from_smallest_to_largest": series[0]["expr"][0]
                > series[-1]["expr"][0],
            }
            for name, series in rows.items()
        }
    return result


def plot_metric_by_depth(metrics: dict, metric: str):
    """One panel per geometry: metric versus mesh columns, with both Haar references."""
    index = summary_index(metrics)
    geometries = sorted({(e["n_modes"], e["n_photons"]) for e in metrics["summary"]})
    n_pairs = max(e["n_pairs"] for e in metrics["summary"])
    depths = sorted(
        {e["layers"] for e in metrics["summary"] if e["layers"] is not None}
    )
    figure, axes_row = plt.subplots(
        1, len(geometries), figsize=(3.2 * len(geometries), 3.4), sharey=True
    )
    for axes, (n_modes, n_photons) in zip(np.atleast_1d(axes_row), geometries):
        for name, color, style in (
            ("lo_haar", LO_HAAR_COLOR, "--"),
            ("fock_haar", FOCK_HAAR_COLOR, ":"),
        ):
            entry = index[(name, n_modes, n_photons, None, n_pairs)]
            mean, std = _mean_std(entry, metric)
            label = (
                "Haar U(m), linear-optics best"
                if name == "lo_haar"
                else "Haar on Fock space"
            )
            axes.axhline(mean, color=color, ls=style, lw=1.2, label=label)
            axes.axhspan(mean - 2 * std, mean + 2 * std, color=color, alpha=0.12, lw=0)
        for template in MESH_TEMPLATES:
            keys = [(template, n_modes, n_photons, L, n_pairs) for L in depths]
            if not all(key in index for key in keys):
                continue
            means = np.array([index[k][f"{metric}_mean"] for k in keys])
            stds = np.array([index[k][f"{metric}_std"] or 0.0 for k in keys])
            axes.errorbar(
                depths,
                means,
                yerr=stds,
                color=TEMPLATE_COLORS[template],
                lw=2,
                marker="o",
                ms=4,
                capsize=2,
                label=TEMPLATE_LABELS[template],
            )
        dimension = index[("lo_haar", n_modes, n_photons, None, n_pairs)][
            "fock_dimension"
        ]
        axes.set_title(
            f"m = {n_modes}, n = {n_photons} (N_F = {dimension})",
            fontsize=9,
            color=TEXT_COLOR,
        )
        axes.set_xlabel("Mesh columns L", fontsize=8, color=TEXT_COLOR)
        axes.set_xscale("log", base=2)
        axes.set_xticks(depths, [str(d) for d in depths])
        if metric == "expressibility":
            axes.set_yscale("log")
        _style_axes(axes)
    first = np.atleast_1d(axes_row)[0]
    first.set_ylabel(METRIC_LABELS[metric], fontsize=8, color=TEXT_COLOR)
    handles, labels = first.get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=8,
        bbox_to_anchor=(0.5, -0.06),
    )
    figure.suptitle(scope_text(metrics), fontsize=8, color=REFERENCE_COLOR, y=1.0)
    figure.tight_layout(rect=(0, 0.04, 1, 0.97))
    return figure


def plot_sample_size(metrics: dict):
    """Expressibility versus sample pairs (Fig. 8 analogue) for every template of the run."""
    index = summary_index(metrics)
    series = sorted({(k[0], k[1], k[2], k[3]) for k in index})
    figure, axes = plt.subplots(figsize=(5.2, 3.6))
    colors = {
        "brick_mzi": TEMPLATE_COLORS["brick_mzi"],
        "lo_haar": LO_HAAR_COLOR,
        "fock_haar": FOCK_HAAR_COLOR,
    }
    for template, n_modes, n_photons, layers in series:
        keys = sorted(
            (k for k in index if k[:4] == (template, n_modes, n_photons, layers)),
            key=lambda k: k[4],
        )
        pairs = [k[4] for k in keys]
        means = [index[k]["expressibility_mean"] for k in keys]
        stds = [index[k]["expressibility_std"] or 0.0 for k in keys]
        label = template if layers is None else f"{template}, L = {layers}"
        axes.errorbar(
            pairs,
            means,
            yerr=stds,
            color=colors.get(template, SERIES_COLORS[4]),
            lw=2,
            marker="o",
            ms=4,
            capsize=2,
            label=label,
        )
    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_xlabel("Sample pairs", fontsize=8, color=TEXT_COLOR)
    axes.set_ylabel(METRIC_LABELS["expressibility"], fontsize=8, color=TEXT_COLOR)
    axes.legend(frameon=False, fontsize=8)
    _style_axes(axes)
    axes.set_title(
        f"m = {series[0][1]}, n = {series[0][2]}\n{scope_text(metrics)}",
        fontsize=8,
        color=TEXT_COLOR,
    )
    figure.tight_layout()
    return figure


__all__ = [
    "evaluate_hypotheses",
    "load_photonic_metrics",
    "plot_metric_by_depth",
    "plot_sample_size",
    "save_figure",
    "summary_index",
]
