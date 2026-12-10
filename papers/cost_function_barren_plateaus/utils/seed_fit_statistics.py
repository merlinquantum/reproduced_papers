"""Mean ± standard deviation over seeds of the per-run variance-decay fits.

Reads ``metrics.json["fits"]`` of each run directory (E6 or E7) and writes
``results/<name>_seed_fits.csv`` with one row per fit key.

Usage
-----
python utils/seed_fit_statistics.py --name e6_haar_variance_first_layer --run-dirs RUN [RUN ...]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import _paths  # noqa: F401
import numpy as np
from cost_function_barren_plateaus.lib.figure_output import RESULTS_DIR


def per_seed_fit_rows(run_dirs: list[Path]) -> list[dict]:
    """Aggregate per-seed fit parameters by fit key.

    Parameters
    ----------
    run_dirs : list of pathlib.Path
        Completed E6 or E7 run directories, one per seed.

    Returns
    -------
    list of dict
        One row per fit key with mean, standard deviation and seed count of
        the exponential log10 slope and the power-law exponent.

    Raises
    ------
    ValueError
        If the first run stores no fits (the deep L = n control does not).
    """
    fits_by_seed = [
        json.loads((run_dir / "metrics.json").read_text())["fits"]
        for run_dir in run_dirs
    ]
    if not fits_by_seed[0]:
        raise ValueError(
            f"{run_dirs[0]}/metrics.json has no per-run fits; use the figure script's seed-mean fits instead"
        )
    rows = []
    for fit_key in fits_by_seed[0]:
        slopes = np.array(
            [fits[fit_key]["exponential"]["slope"] for fits in fits_by_seed]
        )
        exponents = np.array(
            [fits[fit_key]["power_law"]["exponent"] for fits in fits_by_seed]
        )
        rows.append(
            {
                "fit": fit_key,
                "seeds": len(run_dirs),
                "log10_slope_mean": slopes.mean(),
                "log10_slope_std": slopes.std(ddof=1),
                "power_law_exponent_mean": exponents.mean(),
                "power_law_exponent_std": exponents.std(ddof=1),
                "min_exponential_r_squared": min(
                    f[fit_key]["exponential"]["r_squared"] for f in fits_by_seed
                ),
                "min_power_law_r_squared": min(
                    f[fit_key]["power_law"]["r_squared"] for f in fits_by_seed
                ),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dirs", nargs="+", required=True, type=Path)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    rows = per_seed_fit_rows(args.run_dirs)
    output_path = RESULTS_DIR / f"{args.name}_seed_fits.csv"
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(
            f"{row['fit']}: log10 slope {row['log10_slope_mean']:.3f} ± {row['log10_slope_std']:.3f}, "
            f"power exponent {row['power_law_exponent_mean']:.2f} ± {row['power_law_exponent_std']:.2f} "
            f"(n={row['seeds']}, min R² exp {row['min_exponential_r_squared']:.3f} / pow {row['min_power_law_r_squared']:.3f})"
        )
    print(f"written {output_path}")


if __name__ == "__main__":
    main()
