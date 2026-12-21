from __future__ import annotations

import json

import pytest
from common import PROJECT_DIR, build_project_cli_parser, load_runtime_ready_config

EXPECTED_FLAGS = (
    "--arms",
    "--trials",
    "--repetitions",
    "--iterations",
    "--lr",
    "--eval-every",
)


def test_cli_help_exits_cleanly_and_lists_paper_flags(capsys):
    parser, _ = build_project_cli_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    for flag in EXPECTED_FLAGS:
        assert flag in help_text


def test_every_config_is_valid_json_with_a_known_experiment():
    from lib.runner import EXPERIMENT_RUNNERS

    config_paths = sorted((PROJECT_DIR / "configs").glob("*.json"))
    assert len(config_paths) >= 10
    for config_path in config_paths:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        assert config["description"], config_path.name
        assert "<<" not in config_path.read_text(encoding="utf-8")
        resolved = load_runtime_ready_config(config_path.stem)
        assert resolved["experiment"]["name"] in EXPERIMENT_RUNNERS, config_path.name


def test_paper_settings_match_the_paper():
    fig1a = load_runtime_ready_config("fig1a_original")
    assert 2 * fig1a["circuit"]["num_blocks"] * fig1a["circuit"]["block_depth"] == 120
    assert fig1a["trials"] == 200

    fig2 = load_runtime_ready_config("fig2_original")
    assert fig2["circuit"]["num_qubits"] == 10
    assert 2 * fig2["circuit"]["num_blocks"] * fig2["circuit"]["block_depth"] == 132
    assert fig2["data"]["num_images"] == 700
    assert fig2["training"]["lr"] == 0.001
    assert fig2["training"]["iterations"] == 600

    fig4 = load_runtime_ready_config("fig4_original")
    assert fig4["circuit"]["num_qubits"] == 7
    assert fig4["input_state"] == {"kind": "random_layers", "num_layers": 7}
    assert fig4["observable"] == {
        "kind": "heisenberg_ring",
        "coupling_j": 1.0,
        "field_h": 1.0,
    }
