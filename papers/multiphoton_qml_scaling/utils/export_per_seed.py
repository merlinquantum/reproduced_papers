"""Export per-seed results of the completed sweeps to compact CSV files for the notebook.

Usage::

    python utils/export_per_seed.py --e8 <E8 sweep> --e8b <E8b sweep> --e9 <E9 sweep> \
        --e6-spsa <E6 sweep> --e6-adam <E6E7 sweep> \
        --merlin-port <P4_merlin_t09 sweep> --merlin-noise <P4 indistinguishability sweep> \
        --merlin-control <P4 distinguishable control sweep> \
        --p5-photonic <...> --p5-classical <...> --p5-frozen <...> --p5-merlin <...> \
        --p5-raw-floor <...>

Writes two curated files to ``results/`` so the notebook can show individual seeds
without the raw ``outdir/`` run directories (which are not committed):

* ``per_seed_metric_learning.csv``: one row per vowel metric-learning run. ``test_loss``
  follows the convention of the report that published each sweep: the value at the
  300-epoch horizon (last value carried forward, authors' ``tolerant_mean``) for the
  Phase 03 and Phase 04 sweeps, the final-epoch value for the Phase 05 sweeps (whose
  schedule stops at 300 epochs, so the two coincide).
* ``per_seed_unitary_learning.csv``: one row per unitary-learning run (final Eq. 8 and
  identity-permutation closeness, and the second-round full closeness when run).

Only completed runs are read; a sweep with a missing or duplicate run raises.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from plot_common import RESULTS_DIR, load_json, padded, sweep_runs

HORIZON = 300

METRIC_COLUMNS = [
    "source",
    "phase",
    "system",
    "n_photons",
    "embedding_dimension",
    "hidden_width",
    "trainable_parameters",
    "indistinguishability",
    "threshold",
    "lr",
    "plateau_patience",
    "seed",
    "test_loss",
    "test_pair_accuracy",
    "test_nn_accuracy",
    "wall_clock_seconds",
]
UNITARY_COLUMNS = [
    "source",
    "optimizer",
    "n_photons",
    "n_states",
    "target_seed",
    "init_seed",
    "closeness_eq8",
    "closeness_identity_permutation",
    "second_round_closeness_full",
]


def checked_runs(sweep_dir: Path) -> list[dict]:
    """Completed runs of a sweep, after checking they cover the plan exactly once."""
    plan = load_json(sweep_dir / "sweep_plan.json")["planned_runs"]
    runs = sweep_runs(sweep_dir)
    keys = [(str(sorted(r["candidate"].items())), r["repetition"]) for r in runs]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{sweep_dir}: duplicate runs")
    if len(runs) != len(plan):
        raise ValueError(f"{sweep_dir}: {len(runs)} completed of {len(plan)} planned")
    return runs


def metric_rows(sweep_dir: Path, source: str, phase: str, system: str, horizon: bool):
    rows = []
    for run in checked_runs(sweep_dir):
        metrics = load_json(run["path"] / "metrics.json")
        snapshot = load_json(run["path"] / "config_snapshot.json")
        if snapshot["dataset"]["split"] != "authors":
            raise ValueError(f"{run['path']}: not evaluated on the authors' test split")
        model, training = snapshot["model"], snapshot["training"]
        final = metrics["final"]
        test_loss = final["test_loss"]
        if horizon:
            curve = np.load(run["path"] / "curves.npz")["test_loss"]
            test_loss = float(padded(curve, HORIZON)[-1])
        rows.append(
            {
                "source": source,
                "phase": phase,
                "system": system,
                # Classical and raw-feature models have no photons; their config keeps
                # an unused default n_photons, so leave the column empty for them.
                "n_photons": model["n_photons"]
                if model["kind"] in ("quantum", "merlin")
                else "",
                "embedding_dimension": metrics["embedding_dimension"],
                "hidden_width": model["hidden_width"]
                if model["kind"] == "classical"
                else "",
                "trainable_parameters": metrics["trainable_parameters"],
                # 0.0 (fully distinguishable photons) is a real level; only None is empty.
                "indistinguishability": ""
                if model.get("indistinguishability") is None
                else model["indistinguishability"],
                "threshold": training["threshold"],
                "lr": training["lr"] if model["kind"] != "raw_features" else "",
                "plateau_patience": training["plateau_patience"],
                "seed": run["seed"],
                "test_loss": test_loss,
                "test_pair_accuracy": final["test_pair_accuracy"],
                "test_nn_accuracy": final["test_nn_accuracy"],
                "wall_clock_seconds": metrics["wall_clock_seconds"],
            }
        )
    return rows


def unitary_rows(sweep_dir: Path, source: str, optimizer: str):
    rows = []
    for run in checked_runs(sweep_dir):
        metrics = load_json(run["path"] / "metrics.json")
        snapshot = load_json(run["path"] / "config_snapshot.json")
        second = metrics.get("second_round")
        rows.append(
            {
                "source": source,
                "optimizer": optimizer,
                "n_photons": metrics["n_photons"],
                "n_states": metrics["n_states"],
                "target_seed": snapshot["task"]["target_seed"],
                "init_seed": snapshot["task"]["init_seed"],
                "closeness_eq8": metrics["final"]["closeness_eq8"],
                "closeness_identity_permutation": metrics["final"][
                    "closeness_identity_permutation"
                ],
                "second_round_closeness_full": ""
                if second is None
                else second["closeness_full"],
            }
        )
    return rows


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    flags = (
        "--e8 --e8b --e9 --e6-spsa --e6-adam --merlin-port --merlin-noise "
        "--merlin-control --p5-photonic --p5-classical --p5-frozen --p5-merlin "
        "--p5-raw-floor"
    ).split()
    for flag in flags:
        parser.add_argument(flag, type=lambda p: Path(p).resolve(), required=True)
    args = parser.parse_args()

    metric = []
    metric += metric_rows(args.e8, "E8", "03", "photonic (released schedule)", True)
    metric += metric_rows(args.e8b, "E8b", "03", "photonic (stored-log schedule)", True)
    metric += metric_rows(args.e9, "E9", "03", "photonic (stored-log schedule)", True)
    metric += metric_rows(args.merlin_port, "P4_port", "04", "MerLin", True)
    for sweep in (args.merlin_noise, args.merlin_control):
        metric += metric_rows(sweep, "P4_noise", "04", "MerLin (noise model)", True)
    for sweep, system in (
        (args.p5_photonic, "photonic"),
        (args.p5_classical, "classical"),
        (args.p5_frozen, "frozen circuit"),
        (args.p5_merlin, "MerLin"),
        (args.p5_raw_floor, "raw-feature floor"),
    ):
        metric += metric_rows(sweep, "P5_final", "05", system, False)
    unitary = unitary_rows(args.e6_spsa, "E6", "spsa") + unitary_rows(
        args.e6_adam, "E6E7", "adam"
    )

    RESULTS_DIR.mkdir(exist_ok=True)
    write_csv(RESULTS_DIR / "per_seed_metric_learning.csv", METRIC_COLUMNS, metric)
    write_csv(RESULTS_DIR / "per_seed_unitary_learning.csv", UNITARY_COLUMNS, unitary)


if __name__ == "__main__":
    main()
