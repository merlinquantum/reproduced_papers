"""Merge training runs that were split by arm and repetition into one run view.

A paper-scale training experiment can be spread over parallel jobs, each
running one arm and one repetition (``--arms <arm> --seed <base + 1000 r>
--repetitions 1``). This script checks that the shards form the complete
arm-by-repetition matrix of one configuration and writes a merged directory
with the same ``metrics.json`` / ``training_curves.npz`` layout as a single
run, so ``utils/plot_results.py`` and the result tables read it unchanged.

Usage (from ``papers/BP_identity_init``)::

    python utils/merge_training_shards.py --base-seed 1903 \
        --shards outdir/jobs/fig2_*/run_* --output-dir outdir/fig2_merged
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

SEED_STRIDE = 1000
# Keys that legitimately differ between the shards of one experiment.
SHARD_SPECIFIC_KEYS = ("seed", "arm_filter", "outdir", "repetitions", "data_root")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_shard(run_dir: Path, base_seed: int) -> dict:
    """Read one shard and derive its repetition index from its seed.

    Parameters
    ----------
    run_dir : pathlib.Path
        Run directory of the shard.
    base_seed : int
        Seed of repetition 0.

    Returns
    -------
    dict
        ``run_dir``, ``repetition``, ``config``, ``metrics`` and ``curves``.

    Raises
    ------
    ValueError
        If the run did not complete, its files do not match their recorded
        hashes, it holds more than one repetition, or its seed is not
        ``base_seed + 1000 r``.
    """
    status = json.loads((run_dir / "run_status.json").read_text(encoding="utf-8"))
    if status["status"] != "COMPLETED":
        raise ValueError(f"{run_dir}: status is {status['status']}, not COMPLETED.")
    for key in ("config", "metrics"):
        path = run_dir / status[f"{key}_path"]
        if _sha256(path) != status[f"{key}_sha256"]:
            raise ValueError(
                f"{run_dir}: {path.name} does not match its recorded hash."
            )
    config = json.loads((run_dir / status["config_path"]).read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / status["metrics_path"]).read_text(encoding="utf-8"))
    if (
        metrics["experiment"] not in ("training", "merlin_training", "merlin_vqe")
        or metrics["repetitions"] != 1
    ):
        raise ValueError(f"{run_dir}: expected a one-repetition training run.")
    repetition, remainder = divmod(config["seed"] - base_seed, SEED_STRIDE)
    if remainder != 0 or repetition < 0:
        raise ValueError(
            f"{run_dir}: seed {config['seed']} is not {base_seed} + {SEED_STRIDE} r."
        )
    return {
        "run_dir": run_dir,
        "repetition": repetition,
        "config": config,
        "metrics": metrics,
        "curves": np.load(run_dir / metrics["training_curves_path"]),
        "code": status["code"],
    }


def merge_shards(shards: list[dict], output_dir: Path) -> dict:
    """Check coverage and comparability, then write the merged run view.

    Parameters
    ----------
    shards : list[dict]
        Outputs of :func:`load_shard`.
    output_dir : pathlib.Path
        Directory that receives ``metrics.json``, ``training_curves.npz`` and
        ``merge_manifest.json``.

    Returns
    -------
    dict
        The merged metrics.

    Raises
    ------
    ValueError
        If the shards differ in anything but the shard-specific keys, if an
        (arm, repetition) pair is duplicated or missing, or if a value is not
        finite.
    """

    def comparable_config(config: dict) -> dict:
        return {
            key: value
            for key, value in config.items()
            if key not in SHARD_SPECIFIC_KEYS
        }

    reference = comparable_config(shards[0]["config"])
    reference_code = shards[0]["code"]
    arm_names = [arm["name"] for arm in shards[0]["config"]["arms"]]
    cells: dict[tuple[str, int], dict] = {}
    for shard in shards:
        if comparable_config(shard["config"]) != reference:
            raise ValueError(
                f"{shard['run_dir']}: configuration differs from the others."
            )
        if shard["code"] != reference_code:
            raise ValueError(f"{shard['run_dir']}: code state differs from the others.")
        for arm_name in shard["metrics"]["arms"]:
            cell = (arm_name, shard["repetition"])
            if cell in cells:
                raise ValueError(f"Duplicate shard for arm/repetition {cell}.")
            cells[cell] = shard

    repetitions = sorted({repetition for _, repetition in cells})
    expected_cells = {
        (arm, repetition) for arm in arm_names for repetition in repetitions
    }
    if repetitions != list(range(len(repetitions))) or set(cells) != expected_cells:
        missing = sorted(expected_cells - set(cells))
        raise ValueError(
            f"Incomplete arm-by-repetition matrix; repetitions {repetitions}, "
            f"missing {missing}."
        )

    first_metrics = shards[0]["metrics"]
    primary_key = "energy" if first_metrics["objective"] == "energy" else "accuracy"
    merged_arms: dict[str, dict] = {}
    merged_curves: dict[str, np.ndarray] = {}
    # Arrays that are not tied to an arm (e.g. the parameter layout of the
    # photonic adaptation) are the same in every shard.
    for key in shards[0]["curves"].files:
        if key.split("/")[0] not in arm_names:
            merged_curves[key] = shards[0]["curves"][key]
    for arm_name in arm_names:
        repetition_entries = []
        for repetition in repetitions:
            shard = cells[(arm_name, repetition)]
            entry = shard["metrics"]["arms"][arm_name]["repetitions"][0]
            repetition_entries.append(
                {"repetition": repetition, "evaluations": entry["evaluations"]}
            )
            for key in shard["curves"].files:
                if key.startswith(f"{arm_name}/rep0/"):
                    values = shard["curves"][key]
                    if not np.all(np.isfinite(values)):
                        raise ValueError(
                            f"{shard['run_dir']}: non-finite values in {key}."
                        )
                    merged_key = key.replace("/rep0/", f"/rep{repetition}/", 1)
                    merged_curves[merged_key] = values
        final_means = [
            entry["evaluations"][-1][primary_key]["mean"]
            for entry in repetition_entries
        ]
        merged_arms[arm_name] = {
            "repetitions": repetition_entries,
            f"final_{primary_key}_mean_per_repetition": final_means,
            f"final_{primary_key}_mean": float(np.mean(final_means)),
            f"final_{primary_key}_std_across_repetitions": float(np.std(final_means)),
        }

    merged_metrics = {
        **{key: value for key, value in first_metrics.items() if key != "arms"},
        "repetitions": len(repetitions),
        "wall_clock_seconds": float(
            sum(shard["metrics"]["wall_clock_seconds"] for shard in shards)
        ),
        "arms": merged_arms,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / first_metrics["training_curves_path"], **merged_curves
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(merged_metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest = {
        "expected_cells": len(expected_cells),
        "observed_cells": len(cells),
        "coverage": "COMPLETE",
        "code": reference_code,
        "sources": [
            {
                "arm": arm_name,
                "repetition": repetition,
                "seed": cells[(arm_name, repetition)]["config"]["seed"],
                "run_dir": cells[(arm_name, repetition)]["run_dir"].as_posix(),
                "metrics_sha256": _sha256(
                    cells[(arm_name, repetition)]["run_dir"] / "metrics.json"
                ),
            }
            for arm_name, repetition in sorted(cells)
        ],
    }
    (output_dir / "merge_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return merged_metrics


def main(argv: list[str] | None = None) -> int:
    """Merge the shards named on the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shards", type=Path, nargs="+", required=True)
    parser.add_argument("--base-seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    shards = [load_shard(run_dir, args.base_seed) for run_dir in args.shards]
    metrics = merge_shards(shards, args.output_dir)
    for arm_name, arm_metrics in metrics["arms"].items():
        summary = {
            key: value for key, value in arm_metrics.items() if key != "repetitions"
        }
        logger.info("%s: %s", arm_name, json.dumps(summary))
    logger.info(
        "Merged %d shards into %s (coverage COMPLETE)", len(shards), args.output_dir
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
