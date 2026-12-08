"""Export the run evidence the notebook needs into one durable file (``results/notebook_evidence.json``).

Reads only run artifacts (``metrics.json``, ``losses.csv``, ``config_snapshot.json``,
``run_status.json``, ``adapter_state.safetensors``) and diagnostic JSON files, so the
notebook can show learning curves, optimizer-movement evidence and the bfloat16
evaluation issue without depending on the disposable ``outdir/``.

Usage (from the paper folder)::

    python utils/export_notebook_evidence.py --out results/notebook_evidence.json \\
        --run cayley_lr1e-4=outdir/run_20261202-142218 --run cayley_lr2.5e-3=outdir/run_20261203-131612 \\
        --run lora_r1=outdir/run_20261207-101354 --run diagonal=outdir/run_20261207-143905 \\
        --run photonic_n2m8=outdir/run_20261204-103510 --run photonic_n3m8=outdir/run_20261204-195012 \\
        --run smollm2_cayley_100M=outdir/run_20261201-091215 \\
        --run smollm2_known_answer=outdir/run_20261203-094610 \\
        --diagnostic bf16_sums=outdir/diagnose_adapter_sensitivity_llama_lmeval.json \\
        --diagnostic float32_sums=outdir/diagnose_adapter_sensitivity_llama_float32.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file


def _split_metric(metrics: dict, phase: str) -> tuple[str, float]:
    ((task, values),) = metrics[phase].items()
    return task, float(values["word_perplexity"])


def export_run(run_dir: Path) -> dict:
    """Summarise one run: PPLs, learning curve, held-out CE and optimizer movement."""
    status = json.loads((run_dir / "run_status.json").read_text())
    if status["status"] != "COMPLETED":
        raise ValueError(f"{run_dir} is not COMPLETED")
    cfg = json.loads((run_dir / "config_snapshot.json").read_text())
    metrics = json.loads((run_dir / "metrics.json").read_text())
    task, before = _split_metric(metrics, "before_training")
    _, after = _split_metric(metrics, "after_training")
    with (run_dir / "losses.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    lr_sum = sum(float(r["lr"]) for r in rows)
    state = load_file(str(run_dir / "adapter_state.safetensors"))
    flat = torch.cat([t.double().flatten() for t in state.values()])
    noisy = {}
    for key in ("emulation", "photonic_evaluation"):
        for name, row in (metrics.get(key) or {}).items():
            ((_, values),) = row["results"].items()
            noisy[name] = float(values["word_perplexity"])
    training = metrics["training"]
    for value in (before, after, lr_sum):
        if not math.isfinite(value):
            raise ValueError(f"non-finite value in {run_dir}")
    return {
        "run_dir": str(run_dir),
        "started_at": status["started_at"],
        "completed_at": status["completed_at"],
        "code": status.get("code"),
        "backbone": cfg["backbone"]["path"],
        "adapter_type": cfg["adapter"]["type"],
        "init_skew_std": cfg["adapter"].get("init_skew_std", 0.0),
        "site": cfg["adapter"]["sites"],
        "lr": cfg["training"]["lr"],
        "seed": cfg["seed"],
        "params": metrics["parameters"]["adapter_trainable"],
        "eval_task": task,
        "before": before,
        "after": after,
        "change": after / before - 1.0,
        "noisy": noisy,
        "curve": [
            {"step": c["step"], "validation_ppl": c["wikitext_validation_word_ppl"]}
            for c in metrics.get("learning_curve", [])
        ],
        "heldout_ce": [
            {"step": h["step"], "ce": h["heldout_ce"]} for h in training["heldout"]
        ],
        "optimizer_steps": training["optimizer_steps"],
        "tokens_seen": training["tokens_seen"],
        "tokens_per_second": training["tokens_per_second"],
        "train_wall_clock_s": training["wall_clock_seconds"],
        "lr_sum_movement_bound": lr_sum,
        "adapter_abs_max": float(flat.abs().max()),
        "adapter_abs_mean": float(flat.abs().mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="append", default=[], help="name=run_dir")
    parser.add_argument("--diagnostic", action="append", default=[], help="name=json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    evidence = {"runs": {}, "diagnostics": {}}
    for item in args.run:
        name, path = item.split("=", 1)
        evidence["runs"][name] = export_run(Path(path))
    for item in args.diagnostic:
        name, path = item.split("=", 1)
        report = json.loads(Path(path).read_text())
        evidence["diagnostics"][name] = {
            "source": path,
            "reference": report["lm_eval_reference"]["results"],
            "perturbed_adapter": report["perturbed_adapter"]["lm_eval"]["results"],
            "variants": {
                k: v["lm_eval"]["results"] for k, v in report["variants"].items()
            },
            "logit_change_mean_abs": report["perturbed_adapter"]["logits"][
                "mean_abs_change"
            ]
            if "logits" in report["perturbed_adapter"]
            else None,
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(evidence, indent=2) + "\n")
    print(
        f"wrote {args.out} ({len(evidence['runs'])} runs, {len(evidence['diagnostics'])} diagnostics)"
    )


if __name__ == "__main__":
    main()
