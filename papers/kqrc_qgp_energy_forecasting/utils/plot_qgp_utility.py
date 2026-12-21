"""Table I / Fig. 11(e-g) analogue: per-customer MAE distribution and error tiers of the
100-customer, 100-qubit QGP run (simulator) and its classical baselines.

Usage (from the paper folder)::

    python utils/plot_qgp_utility.py --run-dir outdir/run_E7 --name e7_qgp_utility
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from plot_common import INK, INK_2, color, finish, plt
from summarize_results import _load

PAPER_TIERS = {"low_share": 0.49, "medium_share": 0.31, "high_share": 0.20}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()

    metrics, records, source = _load(args.run_dir)
    config = json.loads(
        (Path(args.run_dir) / "config_snapshot.json").read_text(encoding="utf-8")
    )
    low, high = config["params"]["qgp_utility"]["tier_thresholds_kwh"]
    models = list(metrics["tiers"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))

    ax = axes[0]
    all_mae = np.array([r["mae"] for r in records])
    bins = np.linspace(0, np.percentile(all_mae, 99) * 1.05, 30)
    for model in models:
        maes = [r["mae"] for r in records if r["model"] == model]
        ax.hist(
            maes,
            bins=bins,
            histtype="step",
            linewidth=2,
            color=color(model),
            label=model,
        )
    for t in (low, high):
        ax.axvline(t, color=INK_2, linestyle="--", linewidth=1)
    ax.set_xlabel("per-customer MAE (kWh)")
    ax.set_ylabel("customers")
    ax.set_title(
        f"100 customers; tier thresholds {low} / {high}",
        color=INK,
        fontsize=9,
        loc="left",
    )
    ax.legend(fontsize=7)

    ax = axes[1]
    tiers = ["low_share", "medium_share", "high_share"]
    columns = [*models, "paper (hardware)"]
    x = np.arange(len(tiers))
    width = 0.8 / len(columns)
    for i, col in enumerate(columns):
        shares = [
            PAPER_TIERS[t] if col == "paper (hardware)" else metrics["tiers"][col][t]
            for t in tiers
        ]
        style = (
            {"color": "white", "edgecolor": INK, "hatch": "///"}
            if col == "paper (hardware)"
            else {"color": color(col)}
        )
        ax.bar(
            x + (i - (len(columns) - 1) / 2) * width,
            shares,
            width * 0.9,
            label=col,
            **style,
        )
    ax.set_xticks(x, ["low", "medium", "high"])
    ax.set_ylabel("share of customers")
    ax.set_title("error tiers (Table I analogue)", color=INK, fontsize=9, loc="left")
    ax.legend(fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    for path in finish(
        fig,
        "QGP at 100 customers / 100 qubits, simulated (Table I analogue)",
        source["run_dir"],
        args.name,
        extra_label="preliminary (one window, one QGP seed)",
    ):
        print(f"wrote {path.as_posix()}")


if __name__ == "__main__":
    main()
