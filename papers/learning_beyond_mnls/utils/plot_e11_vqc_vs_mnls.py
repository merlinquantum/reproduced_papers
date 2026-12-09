"""Plot E11 (extension): distance from MNLS and test MSE of trained VQCs that interpolate.

Usage: ``python utils/plot_e11_vqc_vs_mnls.py <E11 run dir>``

Only interpolating fits (train MSE <= 1e-8) are plotted, because the E11 scope amendment
in LOG.md (2026-12-07T15:00Z) applies the "far from MNLS" rule to those fits only.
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

INTERPOLATION_MSE = 1e-8


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    run_path, metrics, records = load_run(parser.parse_args().run_dir)
    all_fits = [r for r in records if "depth" in r]
    fits = [r for r in all_fits if r["train_mse"] <= INTERPOLATION_MSE]
    baselines = {
        (b["encoding"], b["n"], b["repetition"]): b for b in records if "depth" not in b
    }
    by_case = defaultdict(list)
    for r in fits:
        by_case[f"{r['encoding']} n={r['n']}"].append(r)
    cases = sorted(by_case)

    plt = apply_style()
    fig, (ax_dist, ax_mse) = plt.subplots(1, 2, figsize=(9.8, 4.0))
    jitter_rng = np.random.default_rng(0)
    for index, (color, case) in enumerate(zip(SERIES_COLORS, cases)):
        rows = by_case[case]
        jitter = jitter_rng.uniform(-0.15, 0.15, len(rows))
        ax_dist.scatter(
            index + jitter,
            [r["rel_distance"] for r in rows],
            s=24,
            color=color,
            edgecolor="white",
            linewidth=0.8,
        )
        mnls_mse = [
            baselines[(r["encoding"], r["n"], r["repetition"])]["B1_mnls_test_mse"]
            for r in rows
        ]
        ax_mse.scatter(
            mnls_mse,
            [r["test_mse"] for r in rows],
            s=24,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            label=f"{case} ({len(rows)} fits)",
        )
    ax_dist.axhline(
        0.1, color=REFERENCE_GRAY, linestyle=":", label="rule threshold 0.1"
    )
    ax_dist.set_xticks(range(len(cases)), cases)
    ax_dist.set_ylim(bottom=0)
    ax_dist.set_ylabel("||beta_Q - beta_MNLS|| / ||beta_MNLS||")
    ax_dist.set_title("Every interpolating VQC is far from MNLS", loc="left")
    ax_dist.legend(fontsize=7)

    low = min(ax_mse.get_xlim()[0], ax_mse.get_ylim()[0])
    high = max(ax_mse.get_xlim()[1], ax_mse.get_ylim()[1])
    ax_mse.plot(
        [low, high], [low, high], ":", color=REFERENCE_GRAY, label="equal test MSE"
    )
    ax_mse.set_xlabel("MNLS test MSE (same data seed)")
    ax_mse.set_ylabel("VQC test MSE")
    ax_mse.set_title("and generalises worse than MNLS", loc="left")
    ax_mse.legend(fontsize=7)

    fig.suptitle(
        f"E11 (extension): trained VQCs that interpolate ({len(fits)}/{len(all_fits)} fits)",
        x=0.01,
        ha="left",
        fontsize=10,
    )
    fig.subplots_adjust(top=0.84, wspace=0.3)
    add_scope_footer(fig, metrics["experiment"], run_path)
    for path in save_figure(fig, run_path, "e11_vqc_vs_mnls"):
        print(path)


if __name__ == "__main__":
    main()
