"""Generate the Phase 5 final sweep configs from the tuning sweeps' selected candidates.

Reads ``summary.json`` of each tuning sweep under ``--sweeps-root`` and applies the tie rule
declared in the Phase 5 comparison plan (smallest learning rate or sigma among tied
candidates), so no value is chosen by hand. Writes ``configs/sweeps/p5_*.json`` and a
``results/phase5/selected_hyperparameters.json`` record.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

METRICS_BAS = [
    "final.mmd_to_training",
    "final.mmd_to_target",
    "final.kl_target_to_model",
    "final.total_variation",
    "final.valid_rate",
    "total_measurements",
]
METRICS_MIXTURE = [
    "final.mmd_to_training",
    "final.mmd_to_validation",
    "final.mmd_to_test",
    "final.mmd_to_target",
    "final.kl_target_to_model",
    "final.total_variation",
]


def selected(sweeps_root: Path, sweep_id: str) -> str:
    """Selected candidate of a tuning sweep; ties resolve to the smallest number in the name."""
    summary = json.loads((sweeps_root / sweep_id / "summary.json").read_text())
    status = json.loads((sweeps_root / sweep_id / "sweep_status.json").read_text())
    if status["status"] != "COMPLETED" or not summary["selected_candidates"]:
        raise ValueError(f"{sweep_id} is not a completed tuning sweep with a selection")
    return min(
        summary["selected_candidates"],
        key=lambda name: [float(x) for x in re.findall(r"\d+\.?\d*", name)],
    )


def write(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweeps-root", type=Path, required=True)
    parser.add_argument("--configs-dir", type=Path, required=True)
    parser.add_argument("--record-dir", type=Path, required=True)
    args = parser.parse_args()
    root, out = args.sweeps_root, args.configs_dir
    record: dict = {}

    adam_lr = float(selected(root, "p5_tune_c4_adam").split("_")[1])
    cma_sigma = float(selected(root, "p5_tune_c4_cmaes").split("_")[1])
    spsa_gain = float(selected(root, "p5_tune_c4_spsa").split("_")[1])
    record["c4"] = {
        "adam_lr": adam_lr,
        "cmaes_sigma0": cma_sigma,
        "spsa_gain": spsa_gain,
    }
    adam_config = "configs/e2_bas_adam_n2000_original.json"
    cma_config = "configs/e3_bas_cmaes_n2000_original.json"
    candidates = []
    for batch in (2000, 20000):
        candidates.append(
            {
                "name": f"adam_n{batch}",
                "config": adam_config,
                "flags": ["--lr", str(adam_lr), "--measurement-batch-size", str(batch)],
            }
        )
        candidates.append(
            {
                "name": f"cmaes_n{batch}",
                "config": cma_config,
                "flags": [
                    "--cmaes-sigma",
                    str(cma_sigma),
                    "--measurement-batch-size",
                    str(batch),
                ],
            }
        )
    seeds = [0, 1, 2, 3, 4]
    write(
        out / "p5_c4_final.json",
        {
            "sweep_id": "p5_c4_final",
            "purpose": "C4 matched-budget comparison with tuned Adam and CMA-ES at N = 2000 and 20000 (budgets 559000 N and 500000 N measurements).",
            "workers": 4,
            "seeds": seeds,
            "candidates": candidates,
            "reported_metrics": METRICS_BAS,
            "selection": {"select": False},
        },
    )
    write(
        out / "p5_spsa_partial.json",
        {
            "sweep_id": "p5_spsa_partial",
            "purpose": "Partial SPSA arm: 27950 steps (10% of the matched budget), selected gain, N = 2000 and 20000. Characterization only.",
            "workers": 4,
            "seeds": seeds,
            "candidates": [
                {
                    "name": f"spsa_n{batch}",
                    "config": adam_config,
                    "flags": [
                        "--optimizer",
                        "spsa",
                        "--max-steps",
                        "27950",
                        "--lr",
                        str(spsa_gain),
                        "--measurement-batch-size",
                        str(batch),
                    ],
                }
                for batch in (2000, 20000)
            ],
            "reported_metrics": METRICS_BAS,
            "selection": {"select": False},
        },
    )

    def rbm_flags(sweep_id: str, hidden: int) -> list[str]:
        name = selected(root, sweep_id)
        match = re.fullmatch(r"lr([\d.]+)_b([\d.]+)", name)
        record[sweep_id] = {"selected": name}
        return [
            "--hidden-units",
            str(hidden),
            "--rbm-lr",
            match.group(1),
            "--rbm-beta1",
            match.group(2),
        ]

    for dataset, config_prefix, sizes, metrics in (
        ("bas", "e9_bas", (27, 30), METRICS_BAS[:-1]),
        ("mixture", "e9_gaussian_mixture", (27, 34), METRICS_MIXTURE),
    ):
        candidates = [
            {
                "name": f"rbm_h{hidden}",
                "config": f"configs/{config_prefix}_rbm_classical.json",
                "flags": rbm_flags(f"p5_tune_rbm_{dataset}_h{hidden}", hidden),
            }
            for hidden in sizes
        ]
        candidates += [
            {
                "name": kind,
                "config": f"configs/{config_prefix}_{kind}_classical.json",
                "flags": [],
            }
            for kind in ("independent_marginal", "uniform")
        ]
        write(
            out / f"p5_e9_{dataset}.json",
            {
                "sweep_id": f"p5_e9_{dataset}",
                "purpose": f"Classical baselines on {dataset}: tuned RBMs matched to the qubit circuit and to the MerLin circuit by parameter count, independent marginals and uniform sampler.",
                "workers": 4,
                "seeds": seeds,
                "candidates": candidates,
                "reported_metrics": metrics,
                "selection": {"select": False},
            },
        )

    write(
        out / "p5_c9_entangler.json",
        {
            "sweep_id": "p5_c9_entangler",
            "purpose": "C9: entangler layout ablation, BAS, L-BFGS-B exact, depth 10, seeds 0 to 9.",
            "workers": 4,
            "seeds": list(range(10)),
            "candidates": [
                {
                    "name": layout,
                    "config": "configs/e2_bas_lbfgsb_exact_original.json",
                    "flags": ["--entangler", layout],
                }
                for layout in ("chow_liu", "random_tree", "nearest_neighbor")
            ],
            "reported_metrics": METRICS_BAS,
            "selection": {"select": False},
        },
    )
    args.record_dir.mkdir(parents=True, exist_ok=True)
    write(args.record_dir / "selected_hyperparameters.json", record)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
