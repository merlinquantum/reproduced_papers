from __future__ import annotations

import pytest
from common import build_project_cli_parser, load_runtime_ready_config


def test_cli_help_exits_cleanly():
    parser, _ = build_project_cli_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0


def test_defaults_match_paper_table_one():
    cfg = load_runtime_ready_config()
    assert cfg["dataset"]["num_devices"] == 10
    assert cfg["dataset"]["samples_per_device"] == 128
    assert cfg["dataset"]["batch_size"] == 32
    assert cfg["training"]["local_iterations"] == 10
    assert cfg["training"]["rounds"] == 100
    assert cfg["training"]["lr"] == 0.01
    assert cfg["training"]["lr_decay"] == 0.001
    assert cfg["model"]["observable_scale"] == 2.0
    assert cfg["model"]["num_qubits"] == 4 and cfg["model"]["num_layers"] == 3
