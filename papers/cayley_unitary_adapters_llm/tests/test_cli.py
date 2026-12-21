"""CLI schema and config files."""

from __future__ import annotations

import json

import pytest
from common import PROJECT_DIR, build_project_cli_parser

from runtime_lib.config import deep_update, load_config

EXPECTED_FLAGS = {
    "--epochs",
    "--batch-size",
    "--grad-accum",
    "--lr",
    "--warmup-steps",
    "--total-tokens",
    "--rank-fraction",
    "--adapter-type",
    "--block-size",
    "--readout",
    "--fixed-kind",
    "--fixed-seed",
    "--lora-rank",
    "--sites",
    "--eval-tasks",
    "--eval-limit",
    "--eval-max-length",
    "--adapter-state",
    "--wikitext-split",
    "--experiment-id",
}


def test_cli_help_exits_cleanly():
    parser, _ = build_project_cli_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0


def test_cli_declares_the_expected_flags():
    schema = json.loads((PROJECT_DIR / "cli.json").read_text())
    flags = {flag for arg in schema["arguments"] for flag in arg["flags"]}
    assert flags == EXPECTED_FLAGS


@pytest.mark.parametrize(
    "config_path",
    sorted((PROJECT_DIR / "configs").glob("*.json")),
    ids=lambda p: p.name,
)
def test_every_config_overlays_defaults_into_a_complete_config(config_path):
    defaults = load_config(PROJECT_DIR / "configs" / "defaults.json")
    cfg = deep_update(defaults, load_config(config_path))
    assert "<<" not in json.dumps(cfg)
    assert cfg["experiment"]["kind"] in {
        "train_adapter",
        "compress_backbone",
        "heal_backbone",
    }
    for key in (
        "backbone",
        "teacher",
        "adapter",
        "data",
        "training",
        "evaluation",
        "outputs",
    ):
        assert key in cfg, key
    if cfg["experiment"]["kind"] == "heal_backbone":
        assert cfg["compression"]["target_total_params"] == 94_800_000
        assert cfg["healing"]["target_ppl_ratio"] == pytest.approx(35.31 / 24.10)
        assert isinstance(cfg["healing"]["export_when_target_missed"], bool)
        assert cfg["healing"]["checkpoint_every_steps"] >= 1
    if cfg["experiment"]["kind"] == "compress_backbone":
        compression = cfg["compression"]
        if compression["rank_allocation"] == "uniform_fraction":
            assert compression["target_total_params"] == 94_800_000
        else:
            assert compression["rank_allocation"] == "uniform_rank_fraction"
            assert compression["target_total_params"] is None
            assert 0.0 < compression["rank_fraction"] <= 1.0
    if cfg["backbone"]["source"] == "svd_compressed":
        assert cfg["backbone"]["compressed_path"].endswith(
            "substitute-backbone-smollm2"
        )
    assert sum(cfg["data"]["mix_weights"].values()) == pytest.approx(1.0)
