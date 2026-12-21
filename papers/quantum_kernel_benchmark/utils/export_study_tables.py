"""Export the complete per-study table of a sweep to ``results/``.

Raw sweep directories under ``outdir/`` are disposable runtime output. Every
figure and table in the README is computed from their study rows, so this
script keeps those rows as one durable, compressed candidate table per
configuration: one row per finished study (identity, tuned hyperparameters,
CV objective, test and training scores, iteration-cap counts, device and wall
time).

The rows go through :func:`summarize_performance.load_sweeps`, which refuses a
set of directories that does not hold every planned study of each seed offset
exactly once, so an exported table is always a complete sweep. Left out:
the fANOVA importances (``importance_*``; the importance runs export them in
``<label>_importances.csv``) and the derived ``primary``, ``primary_train``
and ``higher_is_better`` columns (``primary`` is ``mse_test`` for regression
and ``roc_auc_test`` for classification). Floats are written with 17
significant digits, so they read back exactly.

Output: ``<out-dir>/<label>_studies.csv.gz``.

Example (from the paper folder, ``PYTHONPATH=../..``)::

    python utils/export_study_tables.py --config configs/fair_baseline_classical.json \\
        --sweep-dir outdir/sweep_fair_baseline_classical_offset0 \\
        --out-dir results --label fair_baseline_classical_offset0
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
for path in (PROJECT_DIR.parents[1], PROJECT_DIR, PROJECT_DIR / "utils"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from summarize_performance import load_config_with_defaults, load_sweeps  # noqa: E402

LOGGER = logging.getLogger("export_study_tables")

# Identity columns first, in this order; every other column follows sorted.
LEADING_COLUMNS = [
    "seed_offset",
    "study_index",
    "study_id",
    "dataset",
    "family",
    "variable",
    "task",
    "method",
    "kernel",
    "outer_kernel",
    "measurement",
    "circuit",
    "num_layers",
    "num_qubits",
    "num_photons",
    "cv_objective",
    "mse_test",
    "roc_auc_test",
]

# Added by ``load_sweeps``; recomputable from the metric columns.
DERIVED_COLUMNS = ["primary", "primary_train", "higher_is_better"]


def study_table(sweep_dirs: list[Path], config: str) -> pd.DataFrame:
    """Return every study of a complete sweep, one row each.

    Parameters
    ----------
    sweep_dirs : list of pathlib.Path
        Sweep directories that together hold the configuration's studies.
    config : str
        Sweep configuration, relative to the paper folder.

    Returns
    -------
    pandas.DataFrame
        Study rows sorted by seed offset and study index, without the fANOVA
        importance columns and the derived columns.

    Raises
    ------
    ValueError
        If a seed offset is incomplete or holds duplicated studies (raised by
        ``load_sweeps``).
    """
    table = load_sweeps(sweep_dirs, load_config_with_defaults(config))
    dropped = [c for c in table if c.startswith("importance_") or c in DERIVED_COLUMNS]
    table = table.drop(columns=dropped)
    leading = [c for c in LEADING_COLUMNS if c in table]
    return table[leading + sorted(c for c in table if c not in leading)]


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="Config the sweeps ran")
    parser.add_argument("--sweep-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--label", required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    table = study_table(args.sweep_dir, args.config)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / f"{args.label}_studies.csv.gz"
    table.to_csv(path, index=False, float_format="%.17g")
    offsets = sorted(int(v) for v in table["seed_offset"].unique())
    LOGGER.info(
        "Wrote %s: %d studies, seed offsets %s, %d columns",
        path,
        len(table),
        offsets,
        table.shape[1],
    )


if __name__ == "__main__":
    main()
