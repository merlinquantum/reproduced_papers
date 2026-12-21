"""Plot E4 (Thms. 4, 10, 11): measured E||beta_Q||^2 over the prediction p/(N+1).

Usage: ``python utils/plot_e4_norm_scaling.py <E4 run dir>``
"""

import argparse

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
    run_path, metrics, _ = load_run(parser.parse_args().run_dir)
    plt = apply_style()
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    groups = sorted(metrics["groups"].items())
    for offset, (color, (key, group)) in enumerate(zip(SERIES_COLORS, groups)):
        n_values, ratios, lows, highs = [], [], [], []
        for n, per_n in sorted(group["per_n"].items(), key=lambda item: int(item[0])):
            predicted = per_n["paper_predictions"]["p_full_over_N_plus_1"]
            stat = per_n["norm_sq_complex"]
            # Small horizontal offset so the four series' error bars do not overlap.
            n_values.append(int(n) + 0.06 * (offset - 1.5))
            ratios.append(stat["mean"] / predicted)
            lows.append((stat["mean"] - stat["ci_low"]) / predicted)
            highs.append((stat["ci_high"] - stat["mean"]) / predicted)
        encoding, observable = key.split(",")
        ax.errorbar(
            n_values,
            ratios,
            yerr=[lows, highs],
            marker="o",
            color=color,
            capsize=2,
            label=f"{encoding}, O = {observable}",
        )
    ax.axhline(1.0, color=REFERENCE_GRAY, linestyle=":", label="paper: p/(N+1)")
    ax.set_xlabel("qubits n")
    ax.set_ylabel("measured / predicted E||beta_Q||^2 (95% CI)")
    ax.set_title(
        "E4: random simple quantum models have E||beta||^2 = p/(N+1)", loc="left"
    )
    ax.legend(fontsize=7)
    add_scope_footer(fig, metrics["experiment"], run_path)
    for path in save_figure(fig, run_path, "e4_norm_scaling"):
        print(path)


if __name__ == "__main__":
    main()
