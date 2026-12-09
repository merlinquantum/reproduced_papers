"""Plot E9 (Thm. 6): largest observed sup |f| against the spectrum size p, per sigma constant c.

Usage: ``python utils/plot_e9_thm6_sup.py <E9 run dir>``
"""

import argparse
from collections import defaultdict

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
    by_c = defaultdict(list)
    for key, group in metrics["groups"].items():
        by_c[float(key.split("c=")[1])].append(group)
    plt = apply_style()
    fig, (ax_sup, ax_prob) = plt.subplots(1, 2, figsize=(9.8, 3.9))
    for color, c_value in zip(SERIES_COLORS, sorted(by_c)):
        groups = sorted(by_c[c_value], key=lambda g: g["p"])
        p_values = [g["p"] for g in groups]
        ax_sup.loglog(
            p_values,
            [g["sup_abs_max"] for g in groups],
            marker="o",
            linestyle="none",
            color=color,
            label=f"c = {c_value}",
        )
        ax_prob.semilogx(
            p_values,
            [g["item3_fraction_sup_le_1"] for g in groups],
            marker="o",
            linestyle="none",
            color=color,
            label=f"c = {c_value}",
        )
    ax_sup.axhline(1.0, color=REFERENCE_GRAY, linestyle=":", label="|f| = 1")
    ax_sup.set_xlabel("spectrum size p")
    ax_sup.set_ylabel("max over 100 draws of sup |f| (lower bound)")
    ax_sup.set_title("Largest |f| shrinks as p grows", loc="left")
    ax_prob.set_xlabel("spectrum size p")
    ax_prob.set_ylabel("fraction of draws with sup |f| <= 1")
    ax_prob.set_title("Item 3 depends on the unstated constant c", loc="left")
    ax_sup.legend(fontsize=7)
    ax_prob.legend(fontsize=7)
    fig.suptitle(
        "E9: Thm. 6 random-coefficient functions, sigma = c / (d (log d + log L))",
        x=0.01,
        ha="left",
        fontsize=10,
    )
    fig.subplots_adjust(top=0.84, wspace=0.3)
    add_scope_footer(fig, metrics["experiment"], run_path)
    for path in save_figure(fig, run_path, "e9_thm6_sup"):
        print(path)


if __name__ == "__main__":
    main()
