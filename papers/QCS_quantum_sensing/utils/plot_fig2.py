"""Plot the Fig. 2f reproduction: classification error vs N and vs L.

Usage::

    python papers/QCS_quantum_sensing/utils/plot_fig2.py \
        --sweep-dir <outdir/sweeps/e1_fig2_qcs_layers_...> \
        --ramsey-run <outdir/run_... of fig2_ramsey_bayes_curve_original>

Reads ``summary.json`` of the QCS sweep and ``metrics.json`` of the analytic
Ramsey run. Saves ``fig2_error_vs_N.png`` and ``fig2_error_vs_L_at_N64.png`` in
the sweep directory and in ``results/``.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PAPER_DIR = Path(__file__).resolve().parents[1]
LABEL = "partial RED-tier run (3 restarts x 2 rounds x 40 epochs, 3 seeds)"
# Paper values read from the text / caption of Fig. 2 (N = 2^6).
PAPER_QCS_N64_L64 = 15.0
PAPER_QS_N64 = 41.1


def _save(fig, name: str, sweep_dir: Path) -> None:
    out = sweep_dir / name
    fig.savefig(out, dpi=150, bbox_inches="tight")
    results = PAPER_DIR / "results"
    results.mkdir(exist_ok=True)
    shutil.copy(out, results / name)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sweep-dir", type=Path, required=True)
    parser.add_argument("--ramsey-run", type=Path, required=True)
    args = parser.parse_args()

    summary = json.loads((args.sweep_dir / "summary.json").read_text(encoding="utf-8"))
    ramsey = json.loads((args.ramsey_run / "metrics.json").read_text(encoding="utf-8"))
    points = []
    for name, row in summary["candidates"].items():
        layers, shots = map(int, re.fullmatch(r"L(\d+)_S(\d+)", name).groups())
        metric = row["metrics"]["bayes_error_val_selected"]
        points.append((layers, shots, metric["mean"], metric["std"] or 0.0))

    fig, ax = plt.subplots(figsize=(5.5, 4))
    curve = ramsey["curve"]
    ax.plot(
        [p["sensing_periods_N"] for p in curve],
        [p["bayes_error_percent"] for p in curve],
        "k-",
        label="QS (Ramsey, exact Bayes)",
    )
    s1 = sorted((L, m, s) for L, S, m, s in points if S == 1)
    ax.errorbar(
        [L for L, _, _ in s1],
        [m for _, m, _ in s1],
        yerr=[s for _, _, s in s1],
        fmt="o-",
        color="tab:blue",
        capsize=3,
        label="QCS, L = N, S = 1 (this repo)",
    )
    ax.plot([64], [PAPER_QCS_N64_L64], "r*", ms=12, label="paper QCS, N = 64, L = 64")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Sensing periods N = L x S")
    ax.set_ylabel("Classification error (%) [exact Bayes]")
    ax.set_title(f"Fig. 2f reproduction, R = 6 task\n{LABEL}", fontsize=8)
    ax.legend(fontsize=7)
    _save(fig, "fig2_error_vs_N.png", args.sweep_dir)

    fig, ax = plt.subplots(figsize=(5.5, 4))
    n64 = sorted((L, m, s) for L, S, m, s in points if L * S == 64)
    ax.errorbar(
        [L for L, _, _ in n64],
        [m for _, m, _ in n64],
        yerr=[s for _, _, s in n64],
        fmt="o-",
        capsize=3,
        label="QCS (this repo)",
    )
    qs64 = next(p["bayes_error_percent"] for p in curve if p["sensing_periods_N"] == 64)
    ax.axhline(qs64, color="k", label=f"QS Ramsey, N = 64 ({qs64:.1f} %)")
    ax.plot([64], [PAPER_QCS_N64_L64], "r*", ms=12, label="paper QCS, L = 64")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("Layers L (S = 64 / L)")
    ax.set_ylabel("Classification error (%) [exact Bayes]")
    ax.set_title(f"Error vs L at fixed N = 64\n{LABEL}", fontsize=8)
    ax.legend(fontsize=7)
    _save(fig, "fig2_error_vs_L_at_N64.png", args.sweep_dir)


if __name__ == "__main__":
    main()
