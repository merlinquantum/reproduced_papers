from __future__ import annotations

import json

import pytest
from common import PROJECT_DIR, build_project_cli_parser, load_project_defaults

CONFIG_DIR = PROJECT_DIR / "configs"


def test_cli_help_exits_cleanly():
    parser, _ = build_project_cli_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0


def test_cli_exposes_paper_flags():
    parser, _ = build_project_cli_parser()
    args = parser.parse_args(["--seeds", "0", "1", "--cache", "true"])
    assert args.seeds == [0, 1]


def test_defaults_have_calibrated_scales():
    cfg = load_project_defaults()
    assert cfg["experiment"] == "regression"
    assert cfg["data"]["regression"]["noise_scale"] == pytest.approx(1.25)
    assert (
        cfg["data"]["renyi"]["noise_scale"] == cfg["data"]["topological"]["noise_scale"]
    )


@pytest.mark.parametrize(
    "path", sorted(CONFIG_DIR.glob("*.json")), ids=lambda p: p.name
)
def test_every_config_is_described_and_placeholder_free(path):
    text = path.read_text()
    assert "<<" not in text
    assert json.loads(text)["description"]
