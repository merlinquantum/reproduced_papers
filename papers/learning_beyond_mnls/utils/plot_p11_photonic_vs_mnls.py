"""Plot P11 (photonic adaptation of E11): trained photonic models against beta_MNLS.

Usage: ``python utils/plot_p11_photonic_vs_mnls.py <P11 run dir>``

Left: final train MSE of every fit per case, with the interpolation threshold, so
non-interpolating fits stay visible. Right: test MSE of every fit against the MNLS
test MSE on the same data seed (descriptive; rule R3 uses interpolating fits only,
which are drawn filled while non-interpolating fits are drawn hollow).
"""

import argparse
from collections import defaultdict

import numpy as np
from _results_io import (
    REFERENCE_GRAY,
    SERIES_COLORS,
    TEXT_SECONDARY,
    add_scope_footer,
    apply_style,
    load_run,
    save_figure,
)

ENCODING_LABELS = {
    "photon_number": "single-mode",
    "exponential": "exponential",
    "golomb": "Golomb",
}


def _case_label(record) -> str:
    encoding = ENCODING_LABELS.get(record["encoding"], record["encoding"])
    return (
        f"{encoding}\nn={record['n_photons']}, m={record['n_modes']}\nM={record['M']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    parser.add_argument(
        "--name", default="p11_photonic_vs_mnls", help="output file stem"
    )
    args = parser.parse_args()
    run_path, metrics, records = load_run(args.run_dir)
    threshold = metrics["interpolation_mse"]
    fits = [r for r in records if "init" in r]
    mnls = {
        (b["encoding"], b["n_photons"], b["n_modes"], b["repetition"]): b
        for b in records
        if b.get("baseline")
    }
    by_case = defaultdict(list)
    for r in fits:
        by_case[_case_label(r)].append(r)
    cases = list(by_case)
    n_interpolating = sum(r["train_mse"] <= threshold for r in fits)

    plt = apply_style()
    fig, (ax_mse, ax_test) = plt.subplots(1, 2, figsize=(10.4, 4.3))
    jitter = np.random.default_rng(0)
    for index, (color, case) in enumerate(zip(SERIES_COLORS, cases)):
        rows = by_case[case]
        for init, marker in (("small", "o"), ("uniform", "s")):
            chosen = [r for r in rows if r["init"] == init]
            ax_mse.scatter(
                index + jitter.uniform(-0.15, 0.15, len(chosen)),
                [max(r["train_mse"], 1e-16) for r in chosen],
                s=26,
                marker=marker,
                color=color,
                edgecolor="white",
                linewidth=0.8,
            )
            for interpolating in (True, False):
                subset = [
                    r for r in chosen if (r["train_mse"] <= threshold) == interpolating
                ]
                if not subset:
                    continue
                ax_test.scatter(
                    [
                        mnls[
                            (
                                r["encoding"],
                                r["n_photons"],
                                r["n_modes"],
                                r["repetition"],
                            )
                        ]["B1_mnls_test_mse"]
                        for r in subset
                    ],
                    [r["test_mse"] for r in subset],
                    s=28,
                    marker=marker,
                    facecolor=color if interpolating else "none",
                    edgecolor=color,
                    linewidth=1.2,
                    label=case.replace("\n", ", ") if init == "small" else None,
                )
    for init, marker in (("small", "o"), ("uniform", "s")):
        ax_mse.scatter(
            [], [], marker=marker, color=TEXT_SECONDARY, label=f"init {init}"
        )
    ax_mse.axhline(
        threshold, color=REFERENCE_GRAY, linestyle=":", label="interpolation 1e-8"
    )
    ax_mse.set_yscale("log")
    ax_mse.set_xticks(range(len(cases)), cases, fontsize=7)
    ax_mse.set_ylabel("final train MSE (Adam, lr 0.01)")
    ax_mse.set_title(f"Interpolating fits: {n_interpolating}/{len(fits)}", loc="left")
    ax_mse.legend(fontsize=7)

    ax_test.set_xscale("log")
    ax_test.set_yscale("log")
    low = min(ax_test.get_xlim()[0], ax_test.get_ylim()[0])
    high = max(ax_test.get_xlim()[1], ax_test.get_ylim()[1])
    ax_test.plot(
        [low, high], [low, high], ":", color=REFERENCE_GRAY, label="equal test MSE"
    )
    ax_test.set_xlabel("MNLS test MSE (same data seed)")
    ax_test.set_ylabel("photonic model test MSE")
    ax_test.set_title("Test MSE, all fits (hollow = not interpolating)", loc="left")
    ax_test.legend(fontsize=6.5)
    fig.suptitle(
        "P11 (photonic adaptation of E11): trained MZI meshes, PNR readout, vs MNLS on the same features",
        x=0.01,
        ha="left",
        fontsize=10,
    )
    fig.subplots_adjust(top=0.84, wspace=0.3, bottom=0.2)
    add_scope_footer(fig, metrics["experiment"], run_path)
    for path in save_figure(fig, run_path, args.name):
        print(path)


if __name__ == "__main__":
    main()
