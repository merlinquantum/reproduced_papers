from __future__ import annotations

import pytest
from common import build_project_cli_parser


def test_cli_help_exits_cleanly():
    parser, _ = build_project_cli_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0


def test_cli_exposes_paper_flags():
    parser, _ = build_project_cli_parser()
    namespace = parser.parse_args(
        ["--optimizer", "adam", "--lr", "0.1", "--steps", "3", "--num-clients", "2"]
    )
    assert namespace.optimizer == "adam"
    assert namespace.steps == 3
