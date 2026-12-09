"""Result figures for the MOLGAN-QRL reproduction.

Reads structured metrics from run directories passed on the command line and
writes one comparison figure, both next to the runs and under results/.
Labels follow the scientific-validity policy: reduced 3-seed results are
labelled partial (V2), single-seed paper-accurate runs preliminary.

Usage (from the repository root):

    python papers/MOLGAN-QRL/utils/plot_results.py \
        --molgan-reduced run_A run_B run_C \
        --qrl-reduced run_D run_E run_F \
        --originals "E3 MolGAN SMILES:<run>:53.8,6.32,17" ... \
        --results-dir papers/MOLGAN-QRL/results
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PAPER_ROOT = Path(__file__).resolve().parents[1]
if str(PAPER_ROOT) not in sys.path:
    sys.path.insert(0, str(PAPER_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load(run_dir):
    return json.load(open(Path(run_dir) / "metrics.json"))


def nvu_paper(m):
    """NVU under the paper's definition (distinct valid molecules)."""
    n_valid = m["n_valid_molecules"]
    return round((m["uniqueness_percent"] / 100.0) * n_valid) if n_valid else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--molgan-reduced", nargs="+", default=[], help="MolGAN 3-seed reduced run dirs"
    )
    ap.add_argument(
        "--qrl-reduced",
        nargs="+",
        default=[],
        help="MolGAN-QRL 3-seed reduced run dirs",
    )
    ap.add_argument(
        "--original",
        action="append",
        default=[],
        help="label:run_dir:paper_validity,paper_uniqueness,paper_NVU",
    )
    ap.add_argument("--results-dir", default=str(PAPER_ROOT / "results"))
    args = ap.parse_args()

    molgan = [load(r) for r in args.molgan_reduced]
    qrl = [load(r) for r in args.qrl_reduced]
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

    # Panel A: per-seed reduced pairs (partial, V2: 50 epochs, 3 seeds).
    ax = axes[0]
    metrics = ("validity_percent", "uniqueness_percent", "nvu_paper")
    labels = ("validity %", "uniqueness %", "NVU")
    width = 0.35
    xs = range(len(metrics))
    for offset, group, name in (
        (-width / 2, molgan, "MolGAN"),
        (width / 2, qrl, "MolGAN-QRL"),
    ):
        for mi, key in enumerate(metrics):
            vals = [nvu_paper(m) if key == "nvu_paper" else m[key] for m in group]
            ax.bar(
                mi + offset,
                [sum(vals) / len(vals)] if vals else [0],
                width,
                capsize=3,
                color="#4C72B0" if name == "MolGAN" else "#DD8452",
                label=name if mi == 0 else None,
            )
            # spread across seeds
            if vals:
                ax.scatter(
                    [mi + offset] * len(vals), vals, color="black", s=14, zorder=3
                )
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels)
    ax.set_yscale("symlog", linthresh=1)
    ax.set_title(
        "Reduced 3-seed pairs, 50 epochs (partial, V2)\nmarkers = individual seeds"
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # Panel B: paper-accurate originals vs paper values (preliminary, single seed).
    ax = axes[1]
    ours_labels, ours_nvu, paper_nvu, ours_val, paper_val = [], [], [], [], []
    for spec in args.original:
        label, run_dir, paper = spec.split(":")
        m = load(run_dir)
        pv, pu, pn = (float(x) for x in paper.split(","))
        ours_labels.append(label)
        ours_nvu.append(nvu_paper(m))
        paper_nvu.append(pn)
        ours_val.append(m["validity_percent"])
        paper_val.append(pv)
    ys = range(len(ours_labels))
    ax.scatter(list(ys), ours_val, color="#4C72B0", label="ours: validity %")
    ax.scatter(
        list(ys), paper_val, color="#4C72B0", marker="x", label="paper: validity %"
    )
    ax2 = ax.twinx()
    ax2.scatter(list(ys), ours_nvu, color="#DD8452", label="ours: NVU")
    ax2.scatter(list(ys), paper_nvu, color="#DD8452", marker="x", label="paper: NVU")
    ax.set_xticks(list(ys))
    ax.set_xticklabels(ours_labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("validity % (blue)")
    ax2.set_ylabel("NVU (orange)")
    ax.set_title(
        "Paper-accurate originals, 200 epochs, seed 42 (preliminary)\nX = paper value"
    )
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    for out in (
        results_dir,
        Path(args.molgan_reduced[0]).parent if args.molgan_reduced else results_dir,
    ):
        fig.savefig(out / "figure_results_comparison.png", dpi=160)
        print(f"saved {out / 'figure_results_comparison.png'}")


if __name__ == "__main__":
    raise SystemExit(main())
