"""Fig. 3 analogue: geometric difference g_CQ vs sqrt(N) and model complexity kappa vs N for
the KQRC-RM fidelity kernel against classical kernels.

Usage (from the paper folder)::

    python utils/plot_kernel_diagnostics.py --run-dir outdir/run_E1 --name e1_kernel_diagnostics
"""

from __future__ import annotations

import argparse

import numpy as np
from plot_common import INK, SERIES, finish, plt
from summarize_results import _load, summarize_diagnostics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()

    _, records, source = _load(args.run_dir)
    by_n = summarize_diagnostics(records)["by_N"]
    n_list = np.array([int(n) for n in by_n])
    keys = list(next(iter(by_n.values())))
    classical = [k.removeprefix("g_CQ_") for k in keys if k.startswith("g_CQ_")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))

    ax = axes[0]
    for c, name in zip(SERIES, classical, strict=False):
        mean = np.array([by_n[str(n)][f"g_CQ_{name}"]["mean"] for n in n_list])
        se = np.array([by_n[str(n)][f"g_CQ_{name}"]["se"] for n in n_list])
        ax.errorbar(
            np.sqrt(n_list),
            mean,
            se,
            marker="o",
            markersize=4,
            color=c,
            capsize=2,
            label=name,
        )
    ax.set_xlabel("sqrt(N)")
    ax.set_ylabel("g_CQ = g(K_C || K_Q)")
    ax.set_title(
        "geometric difference (mean, SE over draws)", color=INK, fontsize=9, loc="left"
    )
    ax.legend(fontsize=7)

    ax = axes[1]
    for c, name in zip(["#6a4ce2", *SERIES], ["Q", *classical], strict=False):
        mean = np.array([by_n[str(n)][f"kappa_{name}"]["mean"] for n in n_list])
        label = "quantum (fidelity)" if name == "Q" else name
        ax.plot(n_list, mean, marker="o", markersize=4, color=c, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("N (training points)")
    ax.set_ylabel("model complexity kappa = y^T (K + reg I)^-1 y")
    ax.set_title(
        "model complexity (mean over draws)", color=INK, fontsize=9, loc="left"
    )
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    for path in finish(
        fig,
        "Kernel diagnostics of the KQRC-RM encoding (Fig. 3 analogue)",
        source["run_dir"],
        args.name,
    ):
        print(f"wrote {path.as_posix()}")


if __name__ == "__main__":
    main()
