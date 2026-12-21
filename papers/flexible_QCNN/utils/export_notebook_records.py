"""Export compact per-seed records from the sweeps for ``notebook.ipynb``.

The raw sweeps live in ``outdir/`` (git-ignored). The notebook must show
individual seeds, so this script copies the per-seed evidence it needs into
small committed files under ``results/``:

* ``per_seed_accuracy.csv``: every accuracy record of the Table III QCNNFS
  sweep, the classical-baseline sweep and the merged photonic sweep;
* ``fig6_per_seed.csv``: one row per Fig. 6 run (final losses, test accuracy);
* ``fig6_selected_losses.csv``: per-epoch losses of every Fig. 6 run at its
  selected learning rate;
* ``notebook_sources.json``: the source sweeps and the code commit.

Usage (from the paper folder)::

    python utils/export_notebook_records.py --qcnnfs outdir/<S1> \
        --classical outdir/<S2b> --fig6 outdir/<S3b> \
        --photonic outdir/merged_photonic_stride --out results
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

ACCURACY_COLUMNS = [
    "source",
    "model",
    "pair",
    "stride",
    "seed",
    "split",
    "qae_bits",
    "shots",
    "accuracy",
    "parameters",
]
FIG6_COLUMNS = [
    "pair",
    "model",
    "activation",
    "seed",
    "selected_lr",
    "parameters",
    "final_train_loss",
    "final_val_loss",
    "train_val_gap",
    "test_loss",
    "test_accuracy",
]


def _sweep_records(sweep_dir: Path) -> list[dict]:
    return json.loads((sweep_dir / "summary.json").read_text())["records"]


def _accuracy_rows(source: str, records: list[dict]) -> list[dict]:
    return [
        {
            "source": source,
            "qae_bits": record.get("qae_bits", "n/a"),
            "shots": record.get("shots", "n/a"),
            **{key: record[key] for key in ACCURACY_COLUMNS[1:6] + ["accuracy"]},
            "parameters": record["parameters"],
        }
        for record in records
    ]


def _photonic_rows(merged_dir: Path) -> list[dict]:
    with (merged_dir / "merged_records.csv").open() as handle:
        records = list(csv.DictReader(handle))
    return [
        {
            "source": merged_dir.name,
            "model": record["model"],
            "pair": record["pair"],
            "stride": record["stride"],
            "seed": record["seed"],
            "split": record["split"],
            "qae_bits": "n/a",
            "shots": "n/a",
            "accuracy": record["accuracy"],
            "parameters": record["parameters"],
        }
        for record in records
    ]


def _write(path: Path, columns: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Parse arguments and write the notebook record files."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--qcnnfs", type=Path, required=True)
    parser.add_argument("--classical", type=Path, required=True)
    parser.add_argument("--fig6", type=Path, required=True)
    parser.add_argument("--photonic", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    accuracy_rows = (
        _accuracy_rows(args.qcnnfs.name, _sweep_records(args.qcnnfs))
        + _accuracy_rows(args.classical.name, _sweep_records(args.classical))
        + _photonic_rows(args.photonic)
    )
    _write(args.out / "per_seed_accuracy.csv", ACCURACY_COLUMNS, accuracy_rows)

    fig6_summary = json.loads((args.fig6 / "summary.json").read_text())
    _write(args.out / "fig6_per_seed.csv", FIG6_COLUMNS, fig6_summary["records"])
    selected = {
        (r["pair"], r["model"], r["activation"], str(r["seed"])): float(
            r["selected_lr"]
        )
        for r in fig6_summary["records"]
    }
    with (args.fig6 / "losses.csv").open() as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames)
        loss_rows = [
            row
            for row in reader
            if float(row["lr"])
            == selected[(row["pair"], row["model"], row["activation"], row["seed"])]
        ]
    _write(args.out / "fig6_selected_losses.csv", columns, loss_rows)

    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    sources = {
        "qcnnfs_sweep": args.qcnnfs.name,
        "classical_sweep": args.classical.name,
        "fig6_sweep": args.fig6.name,
        "photonic_merged": args.photonic.name,
        "exported_at_commit": commit,
        "rows": {
            "per_seed_accuracy.csv": len(accuracy_rows),
            "fig6_per_seed.csv": len(fig6_summary["records"]),
            "fig6_selected_losses.csv": len(loss_rows),
        },
    }
    (args.out / "notebook_sources.json").write_text(
        json.dumps(sources, indent=2) + "\n"
    )
    print(json.dumps(sources, indent=2))


if __name__ == "__main__":
    main()
