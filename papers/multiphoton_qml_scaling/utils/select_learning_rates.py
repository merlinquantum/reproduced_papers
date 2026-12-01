"""Phase 05: select each model's learning rate on the validation split.

Usage::

    python utils/select_learning_rates.py --photonic <P5_tune_photonic sweep> \
        --classical <P5_tune_classical sweep> --frozen <P5_tune_frozen sweep>

Applies the rule frozen in the Phase 5 Comparison Plan (``LOG.md``, 2026-11-24T15:30Z):

* metric: mean final validation loss over tuning seeds 100..119 (minimize);
* candidates within 5 % (relative) of the lowest mean are tied; among tied candidates
  the one closest to lr 0.1 in log10 distance wins, then the larger lr.

Writes ``results/p5_lr_selection.{json,md}`` and the final-run sweep specs
``utils/sweeps/P5_final_{photonic,classical,frozen,merlin,raw_floor}.json`` (seeds
0..99 on the authors' split; MerLin uses the photonic model's selected lr, the
raw-feature floor is one deterministic run).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from plot_common import PAPER_DIR, RESULTS_DIR, load_json, sweep_runs

LEARNING_RATES = (0.3, 0.1, 0.03, 0.01)
TUNING_SEEDS = list(range(100, 120))
FINAL_SEEDS = list(range(100))
TIE_TOLERANCE = 0.05
REFERENCE_LR = 0.1
PLAN = "Phase 5 Comparison Plan, LOG.md 2026-11-24T15:30Z"


def tuning_table(sweep_dir: Path, model_keys: tuple[str, ...]) -> dict:
    """Validation losses grouped by model, then learning rate, with integrity checks."""
    grouped: dict[tuple, dict[float, dict[int, float]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for run in sweep_runs(sweep_dir):
        metrics = load_json(run["path"] / "metrics.json")
        if metrics["evaluated_split"] != "validation (authors_validation)":
            raise ValueError(f"{run['path']} was not evaluated on the validation split")
        loss = metrics["final"]["test_loss"]
        if not math.isfinite(loss):
            raise ValueError(f"non-finite validation loss in {run['path']}")
        model = tuple(run["candidate"][k] for k in model_keys)
        lr = float(run["candidate"]["training.lr"])
        if run["seed"] in grouped[model][lr]:
            raise ValueError(f"duplicate run for {model}, lr {lr}, seed {run['seed']}")
        grouped[model][lr][run["seed"]] = loss
    for model, by_lr in grouped.items():
        if sorted(by_lr) != sorted(LEARNING_RATES):
            raise ValueError(f"{model}: learning rates {sorted(by_lr)} != planned")
        for lr, by_seed in by_lr.items():
            if sorted(by_seed) != TUNING_SEEDS:
                raise ValueError(f"{model}, lr {lr}: {len(by_seed)} of 20 tuning seeds")
    return grouped


def select(by_lr: dict[float, dict[int, float]]) -> dict:
    """Apply the frozen selection and tie rule to one model."""
    means = {lr: float(np.mean(list(v.values()))) for lr, v in by_lr.items()}
    stds = {lr: float(np.std(list(v.values()), ddof=1)) for lr, v in by_lr.items()}
    lowest = min(means.values())
    tied = sorted(lr for lr, m in means.items() if m <= lowest * (1 + TIE_TOLERANCE))
    selected = min(
        tied,
        key=lambda lr: (abs(math.log10(lr) - math.log10(REFERENCE_LR)), -lr),
    )
    return {
        "mean_validation_loss": {str(lr): means[lr] for lr in sorted(means)},
        "std_validation_loss": {str(lr): stds[lr] for lr in sorted(stds)},
        "lowest_mean_lr": min(means, key=means.get),
        "tied": tied,
        "selected_lr": selected,
    }


def write_spec(name: str, spec: dict) -> Path:
    path = PAPER_DIR / "utils" / "sweeps" / f"{name}.json"
    path.write_text(json.dumps({"sweep_id": name, **spec}, indent=1) + "\n")
    return path


def final_selection_block(description: str) -> dict:
    return {
        "metric": "final test loss (primary); test pair accuracy and 1-NN accuracy (secondary)",
        "direction": "minimize (loss)",
        "split": "test (authors split, 77 samples)",
        "checkpoint": "final epoch",
        "aggregation": "mean, std, 95% t-interval, median over seeds 0..99",
        "tie_tolerance": "Welch p >= 0.01 (Holm over the 5 primary photonic-vs-classical comparisons) -> not separated",
        "rule": f"comparative sweep, no candidate selected; {description} ({PLAN})",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for flag in ("--photonic", "--classical", "--frozen"):
        parser.add_argument(flag, type=lambda p: Path(p).resolve(), required=True)
    args = parser.parse_args()

    families = {
        "photonic": (args.photonic, ("model.n_photons",)),
        "frozen": (args.frozen, ("model.n_photons",)),
        "classical": (
            args.classical,
            ("model.embedding_dimension", "model.hidden_width"),
        ),
    }
    report = {"plan": PAPER_DIR.name + ": " + PLAN, "inputs": {}, "selection": {}}
    for family, (sweep_dir, keys) in families.items():
        report["inputs"][family] = str(sweep_dir)
        table = tuning_table(sweep_dir, keys)
        report["selection"][family] = [
            {**dict(zip(keys, model)), **select(by_lr)}
            for model, by_lr in sorted(table.items())
        ]

    seeds = {"seed": FINAL_SEEDS}
    lr_of = {
        family: {
            tuple(row[k] for k in families[family][1]): row["selected_lr"]
            for row in rows
        }
        for family, rows in report["selection"].items()
    }
    written = [
        write_spec(
            "P5_final_photonic",
            {
                "purpose": "Phase 05 final runs: photonic BQNN_simulation n = 1..5 at the selected lr, released-code schedule, authors' split.",
                "base_config": "configs/metric_learning_original.json",
                "candidates": [
                    {"model.n_photons": n, "training.lr": lr}
                    for (n,), lr in sorted(lr_of["photonic"].items())
                ],
                "repetitions": seeds,
                "selection": final_selection_block("photonic system"),
            },
        ),
        write_spec(
            "P5_final_frozen",
            {
                "purpose": "Phase 05 final runs: frozen-circuit control n = 1..5 at the selected lr.",
                "base_config": "configs/metric_learning_frozen_circuit.json",
                "candidates": [
                    {"model.n_photons": n, "training.lr": lr}
                    for (n,), lr in sorted(lr_of["frozen"].items())
                ],
                "repetitions": seeds,
                "selection": final_selection_block("frozen-circuit control"),
            },
        ),
        write_spec(
            "P5_final_classical",
            {
                "purpose": "Phase 05 final runs: classical metric learner (d, h) at the selected lr.",
                "base_config": "configs/metric_learning_classical.json",
                "candidates": [
                    {
                        "model.embedding_dimension": d,
                        "model.hidden_width": h,
                        "training.lr": lr,
                    }
                    for (d, h), lr in sorted(lr_of["classical"].items())
                ],
                "repetitions": seeds,
                "selection": final_selection_block("classical baseline"),
            },
        ),
        write_spec(
            "P5_final_merlin",
            {
                "purpose": "Phase 05 final runs: MerLin adaptation n = 1..5 at the photonic model's selected lr, released-code schedule (patience 20, 300 epochs) like every Phase 05 system.",
                "base_config": "configs/metric_learning_merlin.json",
                "constant": {
                    "training.epochs": 300,
                    "training.plateau_patience": 20,
                },
                "candidates": [
                    {"model.n_photons": n, "training.lr": lr}
                    for (n,), lr in sorted(lr_of["photonic"].items())
                ],
                "repetitions": seeds,
                "selection": final_selection_block("MerLin adaptation"),
            },
        ),
        write_spec(
            "P5_final_raw_floor",
            {
                "purpose": "Phase 05 floor: L2-normalized raw features, no training (deterministic; one run).",
                "base_config": "configs/metric_learning_raw_features.json",
                "candidates": [{"model.kind": "raw_features"}],
                "repetitions": {"seed": [0]},
                "selection": final_selection_block("raw-feature floor"),
            },
        ),
    ]
    report["final_specs"] = [str(p.relative_to(PAPER_DIR)) for p in written]

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "p5_lr_selection.json").write_text(json.dumps(report, indent=2))
    lines = [
        "# Phase 05 learning-rate selection (generated by utils/select_learning_rates.py)",
        "",
        "Mean final validation loss over tuning seeds 100..119 (20 per cell); ties within 5 %.",
        "",
        "| family | model | lr 0.3 | lr 0.1 | lr 0.03 | lr 0.01 | tied | selected lr |",
        "|---|---|---:|---:|---:|---:|---|---:|",
    ]
    for family, rows in report["selection"].items():
        for row in rows:
            model = ", ".join(
                f"{k.split('.')[-1]}={row[k]}" for k in families[family][1]
            )
            means = row["mean_validation_loss"]
            cells = " | ".join(f"{means[str(lr)]:.5f}" for lr in LEARNING_RATES)
            lines.append(
                f"| {family} | {model} | {cells} | {row['tied']} | {row['selected_lr']} |"
            )
    markdown = "\n".join(lines) + "\n"
    (RESULTS_DIR / "p5_lr_selection.md").write_text(markdown)
    print(markdown)


if __name__ == "__main__":
    main()
