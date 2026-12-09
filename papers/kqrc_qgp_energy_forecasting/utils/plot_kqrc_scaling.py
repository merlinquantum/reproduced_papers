"""Fig. 10 analogue: KQRC-RM relative error vs system qubits per customer, with and without
inter-stream coupling.

Usage (from the paper folder)::

    python utils/plot_kqrc_scaling.py --run-dir outdir/run_E4 --name e4_kqrc_scaling
"""

from __future__ import annotations

import argparse

import numpy as np
from plot_common import INK, INK_2, SERIES, finish, plt
from summarize_results import _load, summarize_scaling

LABELS = {"chain": "with inter-stream CNOTs", "none": "without inter-stream CNOTs"}
PHOTONIC_LABELS = {
    "chain": "with feedforward coupling",
    "none": "without feedforward coupling",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()

    _, records, source = _load(args.run_dir)
    table = summarize_scaling(records)["by_n_qubits"]
    labels = list(table)  # qubits per customer, or '<m>m<n>p' for the photonic run
    n_list = list(range(len(labels)))
    photonic = not labels[0].isdigit()
    x_label = (
        "modes m, photons n per customer (MerLin adaptation)"
        if photonic
        else "system qubits per customer"
    )
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    ax = axes[0]
    for color, coupling in zip(SERIES, ("chain", "none"), strict=False):
        mean = np.array([table[lab][coupling]["mean_relative_error"] for lab in labels])
        se = np.array([table[lab][coupling]["se"] for lab in labels])
        ax.plot(
            n_list,
            mean,
            marker="o",
            markersize=4,
            color=color,
            label=(PHOTONIC_LABELS if photonic else LABELS)[coupling],
        )
        ax.fill_between(
            n_list, mean - se, mean + se, color=color, alpha=0.15, linewidth=0
        )
    if not photonic:
        ax.axhline(0.30, color=INK_2, linestyle="--", linewidth=1)
        ax.annotate(
            "paper: about 0.26-0.30 from about 8 qubits",
            (n_list[0], 0.30),
            xytext=(0, 3),
            textcoords="offset points",
            fontsize=7,
            color=INK,
        )
    ax.set_xlabel(x_label)
    ax.set_xticks(n_list, labels)
    ax.set_ylabel("relative error  mean|e| / mean|y|")
    ax.set_title(
        "triplet B, mean over 5 windows (band: SE)", color=INK, fontsize=9, loc="left"
    )
    ax.legend(fontsize=7)

    ax = axes[1]
    diff = np.array([table[lab]["chain vs none"]["mean_diff"] for lab in labels])
    se = np.array([table[lab]["chain vs none"]["se_diff"] for lab in labels])
    ax.errorbar(n_list, diff, 2 * se, fmt="o", color=SERIES[0], capsize=2, markersize=4)
    ax.axhline(0, color=INK_2, linewidth=1)
    ax.set_xlabel(x_label)
    ax.set_xticks(n_list, labels)
    ax.set_ylabel("chain - none (relative error)")
    ax.set_title(
        "paired difference, whiskers: 2 SE (decision rule)",
        color=INK,
        fontsize=9,
        loc="left",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    for path in finish(
        fig,
        "PKQRC (MerLin adaptation): modes/photons scaling and coupling"
        if photonic
        else "KQRC-RM qubit scaling and cross-stream coupling (Fig. 10 analogue)",
        source["run_dir"],
        args.name,
    ):
        print(f"wrote {path.as_posix()}")


if __name__ == "__main__":
    main()
