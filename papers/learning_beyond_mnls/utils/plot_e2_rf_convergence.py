"""Plot E2 (Thm. 1): RF-regression error to f_MNLS against the number of features D.

Usage: ``python utils/plot_e2_rf_convergence.py <E2 run dir>``
"""

import argparse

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
    run_path, metrics, _ = load_run(parser.parse_args().run_dir)
    plt = apply_style()
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    m_values = sorted({int(k.split(",")[0].split("=")[1]) for k in metrics["groups"]})
    for color, m_value in zip(SERIES_COLORS, m_values):
        for q_mode, style in (("uniform", "-"), ("importance", "--")):
            group = metrics["groups"][f"M={m_value},q={q_mode}"]
            slope = group["loglog_slope_vs_D"]["slope"]
            ax.loglog(
                group["D"],
                group["mean_error"],
                style,
                marker="o",
                color=color,
                label=f"M={m_value}, q {q_mode} (slope {slope:.2f})",
            )
    d_ref = np.array([10, 1e5])
    anchor = metrics["groups"][f"M={m_values[0]},q=uniform"]["mean_error"][-1]
    ax.loglog(
        d_ref,
        anchor * (d_ref / 1e5) ** -0.5,
        ":",
        color=REFERENCE_GRAY,
        label="D^-1/2 reference",
    )
    ax.set_xlabel("number of random features D")
    ax.set_ylabel("mean ||f_RF - f_MNLS||_mu")
    ax.set_title("E2 (Thm. 1): RF regression converges to f_MNLS as D^-1/2", loc="left")
    ax.legend(fontsize=7, ncol=2)
    add_scope_footer(fig, metrics["experiment"], run_path)
    for path in save_figure(fig, run_path, "e2_rf_convergence"):
        print(path)


if __name__ == "__main__":
    main()
