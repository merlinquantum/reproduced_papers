from __future__ import annotations

import pytest
from common import build_project_cli_parser

EXPECTED_FLAGS = (
    "--task",
    "--polynomial-target",
    "--layers",
    "--initial-state",
    "--epochs",
    "--lr",
    "--repetition",
    "--sweep-id",
)


def test_cli_help_exits_cleanly():
    parser, _ = build_project_cli_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0


def test_cli_declares_the_expected_flags():
    parser, _ = build_project_cli_parser()
    declared = {flag for action in parser._actions for flag in action.option_strings}
    assert set(EXPECTED_FLAGS) <= declared


def test_cli_parses_overrides():
    parser, _ = build_project_cli_parser()
    args = parser.parse_args(
        [
            "--task",
            "polynomial",
            "--layers",
            "3",
            "--lr",
            "0.02",
            "--initial-state",
            "plus",
        ]
    )
    assert args.task == "polynomial"
    assert args.layers == 3
    assert args.lr == 0.02
    assert args.initial_state == "plus"
    with pytest.raises(SystemExit):
        parser.parse_args(["--task", "not_a_task"])
