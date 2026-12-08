"""End-to-end runner checks on a tiny random Llama with the real tokenizer and data."""

from __future__ import annotations

import json
import shutil
from copy import deepcopy

import pytest
from cayley_unitary_adapters_llm.lib import runner as paper_runner
from cayley_unitary_adapters_llm.lib.evaluation import (
    SUPPORTED_TASKS,
    build_task_configs,
    evaluate_benchmarks,
)
from common import PAPER_DATA_DIR, SMOLLM2_DIR, load_runtime_ready_config, tiny_llama

requires_data = pytest.mark.skipif(
    not (PAPER_DATA_DIR / "training_mix").is_dir() or not SMOLLM2_DIR.is_dir(),
    reason="paper data not downloaded into data/cayley_unitary_adapters_llm (README, Data section)",
)

TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
)


@pytest.fixture()
def tiny_data_root(tmp_path):
    """Temporary data root: tiny model + links to the real mix and eval data."""
    paper_dir = tmp_path / "cayley_unitary_adapters_llm"
    paper_dir.mkdir()
    for name in ("training_mix", "wikitext-2-raw-v1", "eval_benchmarks"):
        (paper_dir / name).symlink_to(PAPER_DATA_DIR / name, target_is_directory=True)
    model_dir = paper_dir / "tiny-llama"
    tiny_llama(vocab_size=49152, hidden=32, layers=2).save_pretrained(model_dir)
    for name in TOKENIZER_FILES:
        shutil.copy(SMOLLM2_DIR / name, model_dir / name)
    return tmp_path


def _tiny_cfg(data_root):
    cfg = deepcopy(load_runtime_ready_config())
    cfg["data_root"] = str(data_root)
    cfg["backbone"]["path"] = "cayley_unitary_adapters_llm/tiny-llama"
    # The tiny model has 2 layers; layer 1 up_proj has input dim 32 -> 8 blocks.
    cfg["adapter"]["sites"] = ["model.layers.1.mlp.up_proj"]
    cfg["data"].update(
        {"total_tokens": 12000, "seq_len": 64, "validation_sequences": 4}
    )
    cfg["training"].update(
        {
            "micro_batch_size": 2,
            "grad_accumulation_steps": 2,
            "warmup_steps": 1,
            "eval_every_steps": 20,
        }
    )
    cfg["evaluation"].update({"limit": 1, "batch_size": 1})
    cfg["evaluation"]["emulation_variants"] = [
        {
            "name": "shots_64",
            "shots": 64,
            "depolarizing_lambda": 0.012,
            "readout_error": 0.0068,
            "seed": 0,
        }
    ]
    return cfg


@requires_data
def test_every_benchmark_resolves_to_local_files():
    configs = build_task_configs(list(SUPPORTED_TASKS), PAPER_DATA_DIR, "test")
    names = {c["task"] for c in configs}
    assert {
        "wikitext_test",
        "lambada_openai",
        "boolq",
        "hellaswag",
        "triviaqa",
        "gsm8k",
    } <= names
    assert sum(name.startswith("mmlu_") for name in names) == 57
    for config in configs:
        assert config["dataset_path"] == "parquet"


@requires_data
def test_train_adapter_run_writes_the_evidence_contract(tiny_data_root, tmp_path):
    run_dir = tmp_path / "run"
    paper_runner.train_and_evaluate(_tiny_cfg(tiny_data_root), run_dir)

    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["status"] == "COMPLETED"
    assert status["metrics_path"] == "metrics.json"
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["parameters"]["adapter_trainable"] == 8 * 6
    assert metrics["training"]["optimizer_steps"] >= 1
    for phase in ("before_training", "after_training"):
        assert metrics[phase]["wikitext_test"]["word_perplexity"] > 1.0
    assert (
        metrics["emulation"]["shots_64"]["results"]["wikitext_test"]["word_perplexity"]
        > 1.0
    )
    assert (run_dir / "losses.csv").exists()
    assert (run_dir / "adapter_state.safetensors").exists()
    log = (run_dir / "run.log").read_text()
    for event in (
        "RUN_STARTED",
        "DATASET_READY",
        "TRAINING_STARTED",
        "TRAIN_STEP_COMPLETED",
        "EVALUATION_COMPLETED",
        "METRICS_WRITTEN",
        "RUN_COMPLETED",
    ):
        assert event in log, event


@requires_data
def test_fixed_control_run_skips_training(tiny_data_root, tmp_path):
    cfg = _tiny_cfg(tiny_data_root)
    cfg["adapter"].update(
        {"type": "fixed_bdu", "fixed_kind": "random_orthogonal", "fixed_seed": 1}
    )
    cfg["evaluation"].update({"before_training": False, "emulation_variants": []})
    run_dir = tmp_path / "run_fixed"
    paper_runner.train_and_evaluate(cfg, run_dir)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["parameters"]["adapter_trainable"] == 0
    assert "training" not in metrics
    assert "TRAINING_SKIPPED" in (run_dir / "run.log").read_text()


def test_missing_required_key_fails_and_records_the_error(tmp_path):
    cfg = deepcopy(load_runtime_ready_config())
    del cfg["backbone"]
    run_dir = tmp_path / "run_fail"
    with pytest.raises(KeyError):
        paper_runner.train_and_evaluate(cfg, run_dir)
    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["status"] == "FAILED"
    assert status["error"]["type"] == "KeyError"
    assert "RUN_FAILED" in (run_dir / "run.log").read_text()


def _tiny_heal_cfg(data_root, target_ratio, export_when_target_missed=False):
    cfg = _tiny_cfg(data_root)
    tiny = tiny_llama(vocab_size=49152, hidden=32, layers=2)
    total = sum(p.numel() for p in tiny.parameters())
    projections = sum(
        m.weight.numel() for n, m in tiny.named_modules() if n.endswith("_proj")
    )
    cfg["experiment"].update({"id": "tiny_heal", "kind": "heal_backbone"})
    cfg["teacher"] = dict(cfg["backbone"], kind="hf")
    cfg["adapter"] = {"type": "none", "sites": []}
    cfg["compression"] = {
        "target_total_params": total - projections // 2,
        "rank_allocation": "uniform_fraction",
        "export_dirname": "healed-tiny",
    }
    cfg["healing"] = {
        "target_ppl_ratio": target_ratio,
        "export_when_target_missed": export_when_target_missed,
        "checkpoint_every_steps": 1,
    }
    cfg["training"].update({"eval_every_steps": 1, "max_grad_norm": 1.0})
    cfg["evaluation"]["emulation_variants"] = []
    return cfg


@requires_data
def test_heal_run_stops_at_the_target_and_exports(tiny_data_root, tmp_path):
    run_dir = tmp_path / "run_heal"
    paper_runner.train_and_evaluate(_tiny_heal_cfg(tiny_data_root, 1e12), run_dir)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    healing = metrics["healing"]
    assert healing["target_reached"] is True
    assert healing["stopped_at_step"] == 1 and len(healing["checkpoints"]) == 1
    assert metrics["parameters"]["healed_trainable"] > 0
    for split in ("validation", "test"):
        assert metrics["healed"][f"wikitext_{split}"]["word_perplexity"] > 1.0
    exported = tiny_data_root / "cayley_unitary_adapters_llm" / "healed-tiny"
    assert (exported / "factors.safetensors").exists()
    record = json.loads((exported / "compression.json").read_text())
    assert record["healed"] is True and record["healing_steps"] == 1
    log = (run_dir / "run.log").read_text()
    assert "HEALING_CHECKPOINT" in log and "TRAINING_STOPPED_EARLY" in log


@requires_data
def test_heal_run_that_misses_the_target_does_not_export(tiny_data_root, tmp_path):
    run_dir = tmp_path / "run_heal_miss"
    paper_runner.train_and_evaluate(_tiny_heal_cfg(tiny_data_root, 0.0), run_dir)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["healing"]["target_reached"] is False
    assert "exported_to" not in metrics
    assert (run_dir / "backbone" / "factors.safetensors").exists()
    assert (run_dir / "backbone_checkpoint" / "factors.safetensors").exists()


@requires_data
def test_heal_run_that_misses_the_target_exports_when_configured(
    tiny_data_root, tmp_path
):
    run_dir = tmp_path / "run_heal_miss_export"
    cfg = _tiny_heal_cfg(tiny_data_root, 0.0, export_when_target_missed=True)
    paper_runner.train_and_evaluate(cfg, run_dir)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["healing"]["target_reached"] is False
    assert metrics["exported_with_target_reached"] is False
    exported = tiny_data_root / "cayley_unitary_adapters_llm" / "healed-tiny"
    record = json.loads((exported / "compression.json").read_text())
    assert record["healed"] is True
    assert record["healing_steps"] == metrics["training"]["optimizer_steps"]
    checkpoint = json.loads(
        (run_dir / "backbone_checkpoint" / "compression.json").read_text()
    )
    assert checkpoint["checkpoint"] is True


@requires_data
def test_learning_curve_is_recorded_at_the_configured_steps(tiny_data_root, tmp_path):
    cfg = _tiny_cfg(tiny_data_root)
    cfg["training"]["eval_every_steps"] = 1
    cfg["evaluation"]["curve_every_steps"] = 1
    run_dir = tmp_path / "run_curve"
    paper_runner.train_and_evaluate(cfg, run_dir)
    metrics = json.loads((run_dir / "metrics.json").read_text())
    curve = metrics["learning_curve"]
    assert [point["step"] for point in curve] == [
        h["step"] for h in metrics["training"]["heldout"]
    ]
    assert all(point["wikitext_validation_word_ppl"] > 1.0 for point in curve)
    assert "CURVE_CHECKPOINT" in (run_dir / "run.log").read_text()


@requires_data
def test_learning_curve_interval_must_match_the_evaluations(tiny_data_root, tmp_path):
    cfg = _tiny_cfg(tiny_data_root)
    cfg["training"]["eval_every_steps"] = 2
    cfg["evaluation"]["curve_every_steps"] = 3
    with pytest.raises(ValueError, match="multiple"):
        paper_runner.train_and_evaluate(cfg, tmp_path / "run_bad_curve")


@requires_data
def test_float32_softmax_scores_a_bfloat16_model_without_bfloat16_rounding(
    tiny_data_root,
):
    import torch
    from cayley_unitary_adapters_llm.lib.backbone import load_tokenizer

    cfg = _tiny_cfg(tiny_data_root)
    paper_dir = tiny_data_root / "cayley_unitary_adapters_llm"
    tokenizer = load_tokenizer(str(tiny_data_root), cfg["backbone"])
    model = tiny_llama(vocab_size=49152, hidden=32, layers=2).to(torch.bfloat16)
    eval_cfg = dict(cfg["evaluation"], tasks=["wikitext"], limit=1)

    def word_ppl(softmax_dtype: str) -> float:
        with torch.no_grad():
            results = evaluate_benchmarks(
                model, tokenizer, paper_dir, dict(eval_cfg, softmax_dtype=softmax_dtype)
            )
        return results["wikitext_test"]["word_perplexity"]

    float32_ppl = word_ppl("float32")
    assert float32_ppl != word_ppl("model")
    with torch.no_grad():
        model.model.layers[0].self_attn.v_proj.weight.mul_(1.05)
    assert word_ppl("float32") != float32_ppl


@requires_data
def test_photonic_merlin_adapter_run_writes_the_evidence_contract(
    tiny_data_root, tmp_path
):
    # Phase 4 MerLin adaptation through the unchanged runner: tiny Llama layer 1
    # up_proj (input 32) covered by 2-photon blocks of 10 + 10 + 6 + 6.
    cfg = _tiny_cfg(tiny_data_root)
    cfg["adapter"].update(
        {
            "type": "photonic_bdu",
            "readout": "sign",
            "block_size": None,
            "photonic_blocks": [
                {"n_photons": 2, "n_modes": 4, "count": 2},
                {"n_photons": 2, "n_modes": 3, "count": 2},
            ],
        }
    )
    cfg["evaluation"]["emulation_variants"] = []
    cfg["evaluation"]["photonic_variants"] = [
        {"name": "shots_256", "shots": 256, "phase_imprecision": 0.0, "seed": 0},
        {
            "name": "phase_noise_shots_256",
            "shots": 256,
            "phase_imprecision": 0.01,
            "seed": 0,
        },
    ]
    run_dir = tmp_path / "run"
    paper_runner.train_and_evaluate(cfg, run_dir)

    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["status"] == "COMPLETED"
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["parameters"]["adapter_trainable"] == 2 * 12 + 2 * 6
    assert metrics["training"]["optimizer_steps"] >= 1
    rows = metrics["photonic_evaluation"]
    assert set(rows) == {"shots_256", "phase_noise_shots_256"}
    for row in rows.values():
        assert row["results"]["wikitext_test"]["word_perplexity"] > 1.0
    assert "photonic_shots_256" in (run_dir / "run.log").read_text()


@requires_data
def test_rescoring_a_saved_adapter_reproduces_its_after_training_score(
    tiny_data_root, tmp_path
):
    cfg = _tiny_cfg(tiny_data_root)
    cfg["evaluation"]["emulation_variants"] = []
    trained_dir = tmp_path / "trained"
    paper_runner.train_and_evaluate(deepcopy(cfg), trained_dir)
    trained = json.loads((trained_dir / "metrics.json").read_text())

    rescore_cfg = deepcopy(cfg)
    rescore_cfg["adapter"]["load_state_path"] = str(
        trained_dir / "adapter_state.safetensors"
    )
    rescore_cfg["training"]["epochs"] = 0
    rescore_dir = tmp_path / "rescored"
    paper_runner.train_and_evaluate(rescore_cfg, rescore_dir)
    rescored = json.loads((rescore_dir / "metrics.json").read_text())

    assert rescored["before_training"] == trained["before_training"]
    assert rescored["after_training"] == trained["after_training"]
    assert rescored["loaded_adapter_state"]["tensors"] >= 1
    assert "training" not in rescored
    assert "ADAPTER_STATE_LOADED" in (rescore_dir / "run.log").read_text()

    mismatched = deepcopy(rescore_cfg)
    mismatched["adapter"].update({"type": "lora", "rank": 1})
    with pytest.raises(ValueError, match="does not match the model"):
        paper_runner.train_and_evaluate(mismatched, tmp_path / "mismatched")

    training_too = deepcopy(rescore_cfg)
    training_too["training"]["epochs"] = 1
    with pytest.raises(ValueError, match="requires training.epochs = 0"):
        paper_runner.train_and_evaluate(training_too, tmp_path / "training_too")
