"""CLI wiring and configuration tests for the MOLGAN-QRL paper project."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from runtime_lib.cli import build_cli_parser

PROJECT_DIR = Path(__file__).resolve().parents[1]
CLI_SCHEMA_PATH = PROJECT_DIR / "cli.json"
DEFAULTS_PATH = PROJECT_DIR / "configs" / "defaults.json"


def _build_project_cli_parser():
    schema = json.loads(CLI_SCHEMA_PATH.read_text(encoding="utf-8"))
    schema.setdefault("arguments", [])
    result = build_cli_parser(schema)
    return result[0] if isinstance(result, tuple) else result


def test_cli_help_exits_cleanly():
    parser = _build_project_cli_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0


def test_defaults_config_loads():
    cfg = json.loads(DEFAULTS_PATH.read_text(encoding="utf-8"))
    assert isinstance(cfg, dict)
    assert cfg.get("description"), "defaults.json must carry a description"


def test_runner_exposes_entry_point():
    from lib import runner

    assert callable(runner.train_and_evaluate)
