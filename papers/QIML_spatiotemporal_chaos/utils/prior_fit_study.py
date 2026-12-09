"""Fit every prior generator under one protocol and compare fit quality (Phase 5 plan).

Generators: the QCBM (240 parameters), the MerLin photonic Born machine (156),
and Gaussian mixtures matched to each (80 components = 240, 52 components = 156).
Each is fitted with ``lib.priors.build_prior`` on the same 5,000-sample training
histogram as the forecaster runs of the same seed, at each learning rate of the
predeclared grid. No forecaster is trained.

For each generator the learning rate is selected by the mean squared-L2 loss to
the fit target (training data only). JS to the test histogram is reported
afterwards and does not take part in the selection.

Writes ``<out>/e1_prior_fit_study.json`` and ``<out>/e1_prior_fit_study.md``.

Usage::

    python utils/prior_fit_study.py \
        --config-snapshot outdir/sweeps/e1_main_<ts>/A1_qcbm/seed0/run_<ts>/config_snapshot.json \
        --out results
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR.parents[1]))

from lib.data import load_ks_splits  # noqa: E402
from lib.priors import build_prior, jensen_shannon, make_value_binning  # noqa: E402

logger = logging.getLogger("prior_fit_study")

GENERATORS = {
    "qcbm_240": {"kind": "qcbm", "n_qubits": 10, "n_layers": 8},
    "photonic_156": {
        "kind": "photonic",
        "n_modes": 13,
        "n_photons": 5,
        "computation_space": "unbunched",
    },
    "gmm_240": {"kind": "gmm", "n_components": 80},
    "gmm_156": {"kind": "gmm", "n_components": 52},
}
FIT_LEARNING_RATES = (0.002, 0.01)
SEEDS = (0, 1, 2)
TAIL_THRESHOLD = 3.0


def fit_one(
    base_prior_cfg: dict, overrides: dict, lr: float, seed: int, context: dict
) -> dict:
    """Fit one generator and return its fit diagnostics."""
    prior_cfg = {**base_prior_cfg, **overrides, "fit_lr": lr, "log_every": 10_000}
    start = time.perf_counter()
    prior = build_prior(prior_cfg, context["train"], context["binning"], seed)
    fit_seconds = time.perf_counter() - start
    centers = context["binning"].centers
    mean = float((prior.probs * centers).sum())
    return {
        "seed": seed,
        "fit_lr": lr,
        "trainable_params": prior.trainable_params,
        "l2sq_fit_target": prior.fit["final_unit_losses"][0],
        "js_test": jensen_shannon(prior.probs, context["test_hist"]),
        "js_train": jensen_shannon(prior.probs, context["train_hist"]),
        "sd": float(np.sqrt((prior.probs * centers**2).sum() - mean**2)),
        "tail_mass": float(prior.probs[np.abs(centers) > TAIL_THRESHOLD].sum()),
        "fit_seconds": fit_seconds,
    }


def summarize(fits: dict[str, list[dict]]) -> dict:
    """Per generator and learning rate: mean and sd over seeds, and the selected rate."""
    summary = {}
    for name, records in fits.items():
        by_lr = {}
        for lr in FIT_LEARNING_RATES:
            rows = [record for record in records if record["fit_lr"] == lr]
            if sorted(row["seed"] for row in rows) != list(SEEDS):
                raise ValueError(
                    f"{name} lr={lr}: seeds {[row['seed'] for row in rows]}"
                )
            by_lr[str(lr)] = {
                key: {
                    "mean": float(np.mean([row[key] for row in rows])),
                    "sd": float(np.std([row[key] for row in rows], ddof=1)),
                }
                for key in (
                    "l2sq_fit_target",
                    "js_test",
                    "js_train",
                    "sd",
                    "tail_mass",
                    "fit_seconds",
                )
            }
        selected = min(by_lr, key=lambda lr: by_lr[lr]["l2sq_fit_target"]["mean"])
        summary[name] = {
            "trainable_params": records[0]["trainable_params"],
            "by_fit_lr": by_lr,
            "selected_fit_lr": float(selected),
        }
    return summary


def to_markdown(summary: dict, reference: dict) -> str:
    lines = [
        "# E1 prior generators: fit quality under one protocol (3 seeds, mean ± sd)",
        "",
        f"Data reference: sd {reference['sd']:.3f}, P(|u| > {TAIL_THRESHOLD:g}) = "
        f"{reference['tail_mass']:.4f}; the 5,000-sample fit target itself has JS "
        f"{reference['target_js_test_mean']:.4f} to the test histogram.",
        "",
        "| Generator | Params | Fit lr | Selected | L2² to fit target | JS to test histogram | sd | P(\\|u\\| > 3) | Fit seconds (CPU) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, block in summary.items():
        for lr, stats in block["by_fit_lr"].items():
            selected = "yes" if float(lr) == block["selected_fit_lr"] else ""
            lines.append(
                f"| {name} | {block['trainable_params']} | {lr} | {selected} "
                f"| {stats['l2sq_fit_target']['mean']:.3e} ± {stats['l2sq_fit_target']['sd']:.1e} "
                f"| {stats['js_test']['mean']:.4f} ± {stats['js_test']['sd']:.4f} "
                f"| {stats['sd']['mean']:.3f} ± {stats['sd']['sd']:.3f} "
                f"| {stats['tail_mass']['mean']:.4f} ± {stats['tail_mass']['sd']:.4f} "
                f"| {stats['fit_seconds']['mean']:.1f} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config-snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )
    logging.getLogger("lib").setLevel(logging.WARNING)

    cfg = json.loads(args.config_snapshot.read_text())
    splits = load_ks_splits(cfg)
    train = splits.trajectories["train"][:, : int(cfg["dataset"]["train_window"]) + 1]
    binning = make_value_binning(train, int(cfg["prior"]["n_bins"]))
    context = {
        "train": train,
        "binning": binning,
        "train_hist": binning.histogram(train),
        "test_hist": binning.histogram(splits.trajectories["test"]),
    }
    fits: dict[str, list[dict]] = {name: [] for name in GENERATORS}
    for name, overrides in GENERATORS.items():
        for lr in FIT_LEARNING_RATES:
            for seed in SEEDS:
                record = fit_one(cfg["prior"], overrides, lr, seed, context)
                fits[name].append(record)
                logger.info(
                    "PRIOR_FIT_COMPLETED | generator=%s | %s", name, json.dumps(record)
                )

    centers = binning.centers
    train_hist = context["train_hist"]
    reference = {
        "sd": float(
            np.sqrt((train_hist * centers**2).sum() - (train_hist * centers).sum() ** 2)
        ),
        "tail_mass": float(train_hist[np.abs(centers) > TAIL_THRESHOLD].sum()),
        "target_js_test_mean": float(
            np.mean(
                [
                    jensen_shannon(
                        binning.histogram(
                            np.random.default_rng(seed).choice(
                                train.ravel(),
                                size=int(cfg["prior"]["samples_per_unit"]),
                                replace=False,
                            )
                        ),
                        context["test_hist"],
                    )
                    for seed in SEEDS
                ]
            )
        ),
    }
    summary = summarize(fits)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "e1_prior_fit_study.json").write_text(
        json.dumps({"reference": reference, "summary": summary, "fits": fits}, indent=2)
        + "\n"
    )
    table = to_markdown(summary, reference)
    (args.out / "e1_prior_fit_study.md").write_text(table)
    print(table)


if __name__ == "__main__":
    main()
