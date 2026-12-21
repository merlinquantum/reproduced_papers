"""Plot E3 (Thm. 2, Lemma 8): kernel conditioning and the MNLS norm against p / M^2.

Usage: ``python utils/plot_e3_kernel_concentration.py <E3 run dir>``
"""

import argparse
from collections import defaultdict

import numpy as np
from _results_io import (
    REFERENCE_GRAY,
    SERIES_COLORS,
    add_scope_footer,
    apply_style,
    load_run,
    save_figure,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    run_path, metrics, records = load_run(parser.parse_args().run_dir)
    by_m = defaultdict(list)
    for group in metrics["groups"].values():
        by_m[group["M"]].append(group)
    plt = apply_style()
    fig, (ax_prob, ax_norm) = plt.subplots(1, 2, figsize=(9.8, 3.9))
    for color, m_value in zip(SERIES_COLORS, sorted(by_m)):
        groups = sorted(by_m[m_value], key=lambda g: g["p_over_M_sq"])
        x = [g["p_over_M_sq"] for g in groups]
        ax_prob.semilogx(
            x,
            [g["prob_lambda_min_above_half"] for g in groups],
            marker="o",
            color=color,
            label=f"M={m_value}",
        )
        # Median and interquartile range: the mean is dominated by near-singular K at small p / M^2.
        quartiles = []
        for g in groups:
            ratios = [
                r["mnls_norm_rademacher"] / np.sqrt(m_value)
                for r in records
                if r["M"] == m_value and r["p"] == g["p"]
            ]
            quartiles.append(np.percentile(ratios, [25, 50, 75]))
        quartiles = np.array(quartiles)
        ax_norm.errorbar(
            x,
            quartiles[:, 1],
            yerr=[quartiles[:, 1] - quartiles[:, 0], quartiles[:, 2] - quartiles[:, 1]],
            marker="o",
            color=color,
            capsize=2,
            label=f"M={m_value}",
        )
    ax_norm.set_xscale("log")
    ax_norm.set_yscale("log")
    ax_norm.axhline(2**0.5, color=REFERENCE_GRAY, linestyle=":", label="sqrt(2)")
    ax_prob.set_xlabel("p / M^2")
    ax_prob.set_ylabel("P(lambda_min(K) > 1/2)")
    ax_prob.set_title("Kernel concentrates as p / M^2 grows", loc="left")
    ax_norm.set_xlabel("p / M^2")
    ax_norm.set_ylabel("||beta_MNLS|| / sqrt(M), Rademacher labels\n(median, IQR)")
    ax_norm.set_title("MNLS norm is O(sqrt M) once K is well conditioned", loc="left")
    ax_prob.legend(fontsize=7)
    ax_norm.legend(fontsize=7)
    fig.suptitle("E3: Thm. 2 / Lemma 8", x=0.01, ha="left", fontsize=10)
    fig.subplots_adjust(top=0.84, wspace=0.3)
    add_scope_footer(fig, metrics["experiment"], run_path)
    for path in save_figure(fig, run_path, "e3_kernel_concentration"):
        print(path)


if __name__ == "__main__":
    main()
