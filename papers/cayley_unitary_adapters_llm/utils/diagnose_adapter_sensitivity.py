"""Measure whether an adapter config actually changes the backbone's outputs.

Loads the backbone and adapter of a train-adapter config, takes the first
``--tokens`` tokens of the WikiText-2 test split, and reports how much the
adapter-site output and the final logits change under (a) each configured QPU
emulation variant and (b) a deliberate perturbation of the adapter parameters.
Diagnostic only: writes one JSON report and never trains.

Usage (from the repository root)::

    python papers/cayley_unitary_adapters_llm/utils/diagnose_adapter_sensitivity.py \
        --config papers/cayley_unitary_adapters_llm/configs/l1_llama_v7_cayley_reduced.json \
        --device cuda:0 --out papers/cayley_unitary_adapters_llm/outdir/diagnose_adapter_sensitivity.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd
import torch

PAPER_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PAPER_DIR.parent), str(PAPER_DIR.parent.parent)]

from cayley_unitary_adapters_llm.lib.adapters import (  # noqa: E402
    AdaptedLinear,
    QpuEmulation,
)
from cayley_unitary_adapters_llm.lib.backbone import (  # noqa: E402
    insert_adapters,
    load_causal_lm,
    load_tokenizer,
    trainable_parameters,
)
from cayley_unitary_adapters_llm.lib.evaluation import (  # noqa: E402
    evaluate_benchmarks,
)
from cayley_unitary_adapters_llm.lib.runner import _set_emulation  # noqa: E402
from runtime_lib.config import deep_update, load_config  # noqa: E402
from runtime_lib.dtypes import dtype_torch  # noqa: E402

logger = logging.getLogger("diagnose_adapter_sensitivity")


def _max_and_fraction_changed(reference: torch.Tensor, other: torch.Tensor) -> dict:
    difference = (other.double() - reference.double()).abs()
    return {
        "max_abs_change": float(difference.max()),
        "mean_abs_change": float(difference.mean()),
        "fraction_of_entries_changed": float((difference > 0).double().mean()),
        "reference_mean_abs": float(reference.double().abs().mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--perturbation-std", type=float, default=0.05)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--lm-eval",
        action="store_true",
        help="also run the configured lm-eval tasks before and after the perturbation "
        "and count adapter-site calls during each evaluation",
    )
    parser.add_argument(
        "--eval-limit",
        type=int,
        default=2,
        help="WikiText documents per lm-eval run in --lm-eval mode (default 2)",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )

    cfg = deep_update(
        load_config(PAPER_DIR / "configs" / "defaults.json"), load_config(args.config)
    )
    cfg["evaluation"]["tasks"] = ["wikitext"]
    cfg["evaluation"]["limit"] = args.eval_limit
    data_root = str((PAPER_DIR / cfg["data_root"]).resolve())
    device = torch.device(args.device)
    tokenizer = load_tokenizer(data_root, cfg["backbone"])
    model, _ = load_causal_lm(data_root, cfg["backbone"], device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    adapted = insert_adapters(model, cfg["adapter"], dtype_torch(cfg["dtype"]))
    model.eval()
    site_name = next(iter(adapted))
    site: AdaptedLinear = adapted[site_name]

    text = pd.read_parquet(
        Path(data_root)
        / "cayley_unitary_adapters_llm"
        / "wikitext-2-raw-v1"
        / "wikitext-2-raw-v1"
        / "wikitext-2-raw-v1-test.parquet"
    )["page"][0]
    input_ids = (
        tokenizer(text, return_tensors="pt").input_ids[:, : args.tokens].to(device)
    )

    captured: dict[str, torch.Tensor] = {}

    def capture_transform_output(_module, _inputs, output):
        captured["transform_output"] = output.detach().cpu()

    site.input_transform.register_forward_hook(capture_transform_output)
    call_counts = {"site": 0, "transform": 0}

    def count_site_call(_module, _inputs, _output):
        call_counts["site"] += 1

    def count_transform_call(_module, _inputs, _output):
        call_counts["transform"] += 1

    site.register_forward_hook(count_site_call)
    site.input_transform.register_forward_hook(count_transform_call)

    lm_eval_trace: dict[str, list] = {"model_calls": [], "transform_sums": []}

    def trace_model_call(_module, inputs, kwargs, output):
        ids = kwargs.get("input_ids", inputs[0] if inputs else None)
        lm_eval_trace["model_calls"].append(
            {
                "input_shape": list(ids.shape),
                "input_id_sum": int(ids.sum()),
                "logits_dtype": str(output.logits.dtype),
                "logits_sum": float(
                    output.logits.sum(dim=-1, dtype=torch.float32).double().sum()
                ),
            }
        )

    def trace_transform_call(_module, _inputs, output):
        lm_eval_trace["transform_sums"].append(float(output.double().sum()))

    def run_lm_eval() -> dict:
        call_counts.update(site=0, transform=0)
        lm_eval_trace["model_calls"] = []
        lm_eval_trace["transform_sums"] = []
        handles = [
            model.register_forward_hook(trace_model_call, with_kwargs=True),
            site.input_transform.register_forward_hook(trace_transform_call),
        ]
        model.eval()
        with torch.no_grad():
            results = evaluate_benchmarks(
                model,
                tokenizer,
                Path(data_root) / "cayley_unitary_adapters_llm",
                cfg["evaluation"],
            )
        for handle in handles:
            handle.remove()
        return {
            "results": results,
            "model_calls": list(lm_eval_trace["model_calls"]),
            "transform_sums": list(lm_eval_trace["transform_sums"]),
            "site_calls": call_counts["site"],
            "transform_calls": call_counts["transform"],
            "adapters_enabled": bool(site.adapters_enabled),
        }

    def run() -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            logits = model(input_ids=input_ids).logits.float().cpu()
        return captured["transform_output"], logits

    reference_transform, reference_logits = run()
    report = {
        "config": str(args.config),
        "site": site_name,
        "tokens": int(input_ids.shape[1]),
        "backbone_dtype": str(next(model.parameters()).dtype),
        "transform_output_dtype": str(reference_transform.dtype),
        "variants": {},
    }
    if args.lm_eval:
        report["lm_eval_reference"] = run_lm_eval()
    for variant in cfg["evaluation"]["emulation_variants"]:
        emulation = QpuEmulation(
            shots=int(variant["shots"]),
            depolarizing_lambda=float(variant["depolarizing_lambda"]),
            readout_error=float(variant["readout_error"]),
        )
        _set_emulation(model, emulation, int(variant["seed"]))
        transform, logits = run()
        report["variants"][variant["name"]] = {
            "transform_output": _max_and_fraction_changed(
                reference_transform, transform
            ),
            "logits": _max_and_fraction_changed(reference_logits, logits),
        }
        if args.lm_eval:
            report["variants"][variant["name"]]["lm_eval"] = run_lm_eval()
        _set_emulation(model, None, 0)
    torch.manual_seed(0)
    with torch.no_grad():
        for parameter in trainable_parameters(model):
            parameter.add_(torch.randn_like(parameter) * args.perturbation_std)
    transform, logits = run()
    report["perturbed_adapter"] = {
        "std": args.perturbation_std,
        "transform_output": _max_and_fraction_changed(reference_transform, transform),
        "logits": _max_and_fraction_changed(reference_logits, logits),
    }
    if args.lm_eval:
        report["perturbed_adapter"]["lm_eval"] = run_lm_eval()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    logger.info("wrote %s\n%s", args.out, json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
