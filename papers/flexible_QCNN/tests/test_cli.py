from __future__ import annotations

import pytest
from common import build_project_cli_parser, load_runtime_ready_config


def test_cli_help_exits_cleanly():
    parser, _ = build_project_cli_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0


def test_defaults_config_targets_table3_settings():
    cfg = load_runtime_ready_config()
    assert cfg["experiment"] == "table3_stride_accuracy"
    assert cfg["dataset"]["name"] == "mnist"
    assert cfg["dataset"]["image_size"] == 4
    assert cfg["dataset"]["pairs"] == [[6, 9], [3, 6]]
    assert cfg["model"]["stride_settings"] == [[1, 1], [1, 2], [2, 1]]


def test_cli_stride_flags_are_declared():
    parser, _ = build_project_cli_parser()
    args = parser.parse_args(
        [
            "--stride",
            "3",
            "--pool-stride",
            "2",
            "--kernel-size",
            "4",
            "--experiment",
            "resource_audit",
        ]
    )
    assert args.stride == 3
    assert args.pool_stride == 2
    assert args.kernel_size == 4
    assert args.experiment == "resource_audit"
