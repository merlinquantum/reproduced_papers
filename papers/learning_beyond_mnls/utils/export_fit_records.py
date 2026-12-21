"""Export compact per-fit and per-baseline records of an E11 or P11 run to ``results/``.

``outdir/`` is not committed, but the notebook must show individual seeds. This
writes the fields it needs, unchanged, from a completed run's ``records.json``.

Usage (from the paper folder)::

    python utils/export_fit_records.py outdir/run_20261207-163420 --name e11_fits
    python utils/export_fit_records.py outdir/run_20261208-194031 --name p11_parity_fits
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _results_io import RESULTS_DIR, load_run  # noqa: E402

FIT_FIELDS = (
    "encoding",
    "n",
    "n_photons",
    "n_modes",
    "readout",
    "depth",
    "init",
    "optimizer",
    "repetition",
    "M",
    "p",
    "n_features",
    "n_parameters",
    "steps",
    "train_mse",
    "test_mse",
    "rel_distance",
    "norm_ratio",
    "row_space_fraction",
    "rel_distance_to_target",
    "fit_seconds",
)
BASELINE_FIELDS = (
    "encoding",
    "n",
    "n_photons",
    "n_modes",
    "repetition",
    "M",
    "n_features",
    "mnls_norm",
    "mnls_rel_distance_to_target",
    "B1_mnls_test_mse",
    "B2_rf_D1M_test_mse",
    "B2_rf_D4M_test_mse",
    "B2_rf_D16M_test_mse",
    "B3_ridge_cv_test_mse",
    "B4_rbf_cv_test_mse",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir")
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    run_path, metrics, records = load_run(args.run_dir)
    fits = [
        {k: r[k] for k in FIT_FIELDS if k in r}
        for r in records
        if not r.get("baseline")
    ]
    baselines = [
        {k: r[k] for k in BASELINE_FIELDS if k in r}
        for r in records
        if r.get("baseline")
    ]
    out = RESULTS_DIR / f"{args.name}.json"
    out.write_text(
        json.dumps(
            {
                "source": f"outdir/{run_path.name}",
                "experiment": metrics["experiment"],
                "seed": metrics["seed"],
                "wall_clock_seconds": metrics["wall_clock_seconds"],
                "fits": fits,
                "baselines": baselines,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    print(f"{out} ({len(fits)} fits, {len(baselines)} baseline rows)")


if __name__ == "__main__":
    main()
