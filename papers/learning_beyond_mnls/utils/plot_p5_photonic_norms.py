"""Plot P5 (photonic adaptation of E5/E7): random photonic vs 2-design Fourier models.

Usage: ``python utils/plot_p5_photonic_norms.py <P5 run dir>``

Left: E Sum|c|^2 divided by the 2-design value, with 95% CI, against the Fock
dimension N (rule R1). Right: E_U Var_x f against N, log-log (rule R2 and the post-hoc
matched comparison). Arms: Haar interferometers on U(m) (photonic, MerLin) and Haar
unitaries on U(N) on the same Fock space (2-design control).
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

SERIES = [
    ("photonic", "exponential", "photonic, exponential encoding"),
    ("unitary_2design", "exponential", "2-design control, exponential encoding"),
    ("photonic", "photon_number", "photonic, single-mode encoding"),
    ("unitary_2design", "photon_number", "2-design control, single-mode encoding"),
]


READOUT_LABELS = {
    "mean_n0": "O = (2 n_0 - n)/n (single-photon readout, superseded)",
    "parity_n0": "O = (-1)^{n_0} (parity)",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    parser.add_argument("--name", default="p5_photonic_norms", help="output file stem")
    args = parser.parse_args()
    run_path, metrics, _ = load_run(args.run_dir)
    # Runs before the readout key existed used the mean photon number (README, superseded readout).
    observable = READOUT_LABELS[metrics.get("readout", "mean_n0")]
    series = defaultdict(list)
    for key, group in metrics["groups"].items():
        arm, encoding = key.split(",")[:2]
        series[(arm, encoding)].append(group)
    plt = apply_style()
    fig, (ax_ratio, ax_var) = plt.subplots(1, 2, figsize=(10.0, 4.0))
    for color, (arm, encoding, label) in zip(SERIES_COLORS, SERIES):
        groups = sorted(series[(arm, encoding)], key=lambda g: g["N"])
        Ns = [g["N"] for g in groups]
        style = "-" if arm == "photonic" else "--"
        ratio = [g["ratio_to_two_design"] for g in groups]
        low = [
            g["ratio_to_two_design"]
            - g["sum_sq_all"]["ci_low"] / g["two_design_sum_sq"]
            for g in groups
        ]
        high = [
            g["sum_sq_all"]["ci_high"] / g["two_design_sum_sq"]
            - g["ratio_to_two_design"]
            for g in groups
        ]
        ax_ratio.errorbar(
            Ns,
            ratio,
            yerr=[low, high],
            fmt="o" + style,
            color=color,
            capsize=2,
            label=label,
        )
        slope = metrics["concentration"][f"{arm},{encoding}"]["loglog_slope_var_x_vs_N"]
        ax_var.loglog(
            Ns,
            [g["var_x"]["mean"] for g in groups],
            "o" + style,
            color=color,
            label=f"{label} (slope {slope['slope']:.2f})",
        )
    ax_ratio.axhline(1.0, color=REFERENCE_GRAY, linestyle=":", label="2-design value")
    ax_ratio.set_xscale("log")
    ax_ratio.set_xlabel("Fock-space dimension N = C(m + n - 1, n)")
    ax_ratio.set_ylabel("E Sum|c|^2 / 2-design value (95% CI)")
    ax_ratio.set_title("Mean square relative to the 2-design value", loc="left")
    ax_var.set_xlabel("Fock-space dimension N")
    ax_var.set_ylabel("E_U Var_x f (200 draws)")
    ax_var.set_title("Variance over x against Fock-space dimension", loc="left")
    ax_ratio.legend(fontsize=7)
    ax_var.legend(fontsize=7)
    fig.suptitle(
        f"P5 (photonic adaptation of E5/E7): Haar on U(m) vs Haar on U(N), PNR, {observable}",
        x=0.01,
        ha="left",
        fontsize=10,
    )
    fig.subplots_adjust(top=0.84, wspace=0.3)
    add_scope_footer(fig, metrics["experiment"], run_path)
    for path in save_figure(fig, run_path, args.name):
        print(path)


if __name__ == "__main__":
    main()
