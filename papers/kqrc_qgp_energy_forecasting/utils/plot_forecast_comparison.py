"""Fig. 7(a)/(b), Fig. 5 analogues: forecast MAE per model, paired improvements, horizons.

Usage (from the paper folder)::

    python utils/plot_forecast_comparison.py --run-dir outdir/run_E3 \
        [--run-dir outdir/run_E3_per_series:_per_series] --name e3_kqrc_benchmark

Works for ``kqrc_benchmark`` (triplets; focus KQRC-RM vs ESN-KRR, paper 36.9%) and
``qgp_groups`` (groups; focus QGP vs LMC GP, paper 62.0%). For QGP runs it also plots
the training NLL curves (Fig. 11a analogue).
"""

from __future__ import annotations

import argparse

import numpy as np
from plot_common import INK, INK_2, color, finish, plt
from summarize_results import _load, summarize_benchmark

FOCUS = {
    "kqrc_benchmark": ("kqrc_rm", "esn_krr", 0.3692, "triplet"),
    "qgp_groups": ("qgp", "gp_lmc", 0.6201, "group"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", action="append", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument(
        "--focus",
        default=None,
        help="model whose paired improvements are shown (default: the paper's model)",
    )
    args = parser.parse_args()

    loaded = [_load(spec) for spec in args.run_dir]
    experiment = loaded[0][0]["experiment"]
    records = [row for _, rows, _ in loaded for row in rows]
    focus, paper_baseline, paper_gain, scope_key = FOCUS[experiment]
    focus = args.focus or focus
    comparisons = summarize_benchmark(records, experiment)["comparisons"]
    scopes = list(comparisons)
    models = list(comparisons[scopes[0]]["models"])

    n_panels = 4 if experiment == "qgp_groups" else 3
    fig, axes = plt.subplots(1, n_panels, figsize=(4.2 * n_panels, 3.8))

    # Panel 1: mean MAE per model and scope, SE over customer x realization units.
    ax = axes[0]
    width = 0.8 / len(models)
    for i, model in enumerate(models):
        means = [comparisons[s]["models"][model]["mean"] for s in scopes]
        ses = [comparisons[s]["models"][model]["se"] for s in scopes]
        x = np.arange(len(scopes)) + (i - (len(models) - 1) / 2) * width
        ax.bar(x, means, width * 0.9, color=color(model), label=model)
        ax.errorbar(x, means, ses, fmt="none", ecolor=INK, elinewidth=1, capsize=2)
    ax.set_xticks(np.arange(len(scopes)), [f"{scope_key} {s}" for s in scopes])
    ax.set_ylabel("mean MAE per customer (kWh)")
    ax.set_title("MAE (bars: mean, whiskers: SE)", color=INK, fontsize=9, loc="left")

    # Panel 2: paired improvement 1 - MAE_focus / MAE_other with bootstrap CI ("all" scope).
    ax = axes[1]
    scope = "all" if "all" in comparisons else scopes[0]
    paired = {
        k.split(" vs ")[1]: v
        for k, v in comparisons[scope]["paired"].items()
        if k.startswith(focus + " vs ")
    }
    others = list(paired)
    for j, other in enumerate(others):
        p = paired[other]
        lo, hi = p["improvement_ci95"]
        ax.errorbar(
            p["improvement"],
            j,
            xerr=[[p["improvement"] - lo], [hi - p["improvement"]]],
            fmt="o",
            color=color(other),
            ecolor=color(other),
            markersize=6,
            capsize=3,
        )
        verdict = {"a better": f"{focus} better", "b better": f"{other} better"}.get(
            p["verdict_2se"], "tie (within 2 SE)"
        )
        ax.annotate(
            verdict,
            (hi, j),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=7,
            color=INK_2,
        )
    ax.axvline(0, color=INK_2, linewidth=1)
    ax.axvline(paper_gain, color=INK, linewidth=1, linestyle="--")
    ax.annotate(
        f"paper: {paper_gain:.1%} vs {paper_baseline}",
        (paper_gain, len(others) - 0.5),
        xytext=(3, 0),
        textcoords="offset points",
        fontsize=7,
        color=INK,
    )
    ax.set_yticks(range(len(others)), others)
    ax.set_ylim(-0.6, len(others) - 0.2)
    ax.set_xlabel(f"improvement of {focus}: 1 - MAE_{focus} / MAE_other")
    ax.set_title(
        f"paired improvement, {scope_key}={scope} (95% bootstrap CI)",
        color=INK,
        fontsize=9,
        loc="left",
    )

    # Panel 3: MAE per forecast horizon (Fig. 5 analogue).
    ax = axes[2]
    for model in models:
        curve = comparisons[scope]["per_horizon_mae"][model]
        ax.plot(
            range(1, len(curve) + 1),
            curve,
            marker="o",
            markersize=4,
            color=color(model),
        )
        if len(models) <= 4:  # direct labels only while they stay legible
            ax.annotate(
                model,
                (len(curve), curve[-1]),
                xytext=(4, 0),
                textcoords="offset points",
                fontsize=7,
                color=INK_2,
                va="center",
            )
    ax.set_xlabel("forecast horizon (h)")
    ax.set_ylabel("MAE (kWh)")
    ax.set_xticks(range(1, len(curve) + 1))
    ax.set_title(
        f"MAE per horizon, {scope_key}={scope}", color=INK, fontsize=9, loc="left"
    )

    if experiment == "qgp_groups":
        ax = axes[3]
        for model in [m for m in models if m.startswith(("qgp", "pqgp"))]:
            histories = [
                r["info"]["nll_history"]
                for r in records
                if r["model"] == model and r["info"]
            ]
            for h in histories:
                h = np.asarray(h)
                ax.plot(
                    range(1, len(h) + 1),
                    (h - h[-1]) / max(abs(h[0] - h[-1]), 1e-12),
                    color=color(model),
                    alpha=0.25,
                    linewidth=1,
                )
        ax.set_xlabel("Adam iteration")
        ax.set_ylabel("(NLL - final) / (initial - final)")
        ax.set_title(
            "QGP / PQGP training NLL (each fit; Fig. 11a analogue)",
            color=INK,
            fontsize=9,
            loc="left",
        )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.94),
        ncol=len(models),
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.88))
    titles = {
        "kqrc_benchmark": "KQRC-RM vs classical reservoirs and controls (Fig. 7a / Fig. 5 analogue)",
        "qgp_groups": "QGP vs classical GPs and persistence (Fig. 7b / Fig. 6 / Fig. 11a analogue)",
    }
    title, run_dir = titles[experiment], loaded[0][2]["run_dir"]
    if "merlin" in focus:  # write next to the adaptation run, not the Phase 3 run
        title = f"{focus} (MerLin adaptation) vs the Phase 3 models"
        run_dir = loaded[-1][2]["run_dir"]
    for path in finish(fig, title, run_dir, args.name):
        print(f"wrote {path.as_posix()}")


if __name__ == "__main__":
    main()
