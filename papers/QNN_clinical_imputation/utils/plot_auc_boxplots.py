"""Box plots of per-seed downstream AUC (layout of the paper's Fig. 4-6).

Reads a comparison table written by ``utils/compare_methods.py`` and draws one
box per selected method. The figure is saved next to the table and, when
``--results-dir`` is given, also there.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def plot_auc_boxplots(
    table_path: Path,
    methods: list[str],
    title: str,
    scope_label: str,
    output_paths: list[Path],
) -> None:
    """Draw the box plot.

    Parameters
    ----------
    table_path : pathlib.Path
        ``<prefix>.json`` written by ``utils/compare_methods.py``.
    methods : list[str]
        Methods to show, in plotting order.
    title : str
        Figure title.
    scope_label : str
        Result-scope label printed on the figure (for example
        ``"partial: simulation only, inferred protocol"``).
    output_paths : list[pathlib.Path]
        Files to write.
    """
    table = json.loads(table_path.read_text(encoding="utf-8"))
    values = [table["per_seed_auc"][name] for name in methods]
    figure, axis = plt.subplots(figsize=(1.6 * len(methods) + 2.5, 4.5))
    axis.boxplot(values, showmeans=True)
    axis.set_xticks(range(1, len(methods) + 1), methods, rotation=30, ha="right")
    axis.set_ylabel("Downstream AUC (per-seed mean over folds)")
    axis.set_title(f"{title}\n{scope_label}; {len(table['seeds'])} seeds", fontsize=10)
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    for path in output_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path, help="comparison table JSON")
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--scope-label", required=True)
    parser.add_argument("--name", required=True, help="output file stem")
    parser.add_argument(
        "--results-dir", type=Path, default=None, help="second output folder"
    )
    args = parser.parse_args()
    outputs = [args.table.parent / f"{args.name}.png"]
    if (
        args.results_dir is not None
        and args.results_dir.resolve() != args.table.parent.resolve()
    ):
        outputs.append(args.results_dir / f"{args.name}.png")
    plot_auc_boxplots(args.table, args.methods, args.title, args.scope_label, outputs)


if __name__ == "__main__":
    main()
