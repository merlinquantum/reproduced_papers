from __future__ import annotations

import json

import pytest
from common import PROJECT_DIR, build_project_cli_parser, load_runtime_ready_config


def test_cli_help_exits_cleanly():
    parser, _ = build_project_cli_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0


def test_project_is_qcs_quantum_sensing():
    assert PROJECT_DIR.name == "QCS_quantum_sensing"
    assert (PROJECT_DIR / "cli.json").exists()


def test_cli_flags_map_to_existing_config_keys():
    defaults = load_runtime_ready_config()
    schema = json.loads((PROJECT_DIR / "cli.json").read_text())
    for argument in schema["arguments"]:
        node = defaults
        for key in argument["apply"]["path"].split("."):
            assert key in node, (
                f"{argument['flags']} targets missing key {argument['apply']['path']}"
            )
            node = node[key]


@pytest.mark.parametrize(
    "config_path",
    sorted((PROJECT_DIR / "configs").glob("*.json")),
    ids=lambda p: p.name,
)
def test_every_config_has_description_and_no_placeholder(config_path):
    text = config_path.read_text()
    assert "<<" not in text
    assert "description" in json.loads(text)


def test_train_and_evaluate_writes_contract_artifacts(tmp_path):
    from lib import runner as qcs_runner

    cfg = load_runtime_ready_config()
    cfg["data_root"] = str(tmp_path / "data")
    cfg["task"]["num_samples_per_class"] = 60
    cfg["training"].update(num_models=1, num_rounds=1, epochs_per_round=1)
    cfg["selection"]["top_k"] = 1
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    metrics = qcs_runner.train_and_evaluate(cfg, run_dir)

    for name in (
        "run_status.json",
        "config_snapshot.json",
        "metrics.json",
        "candidates.csv",
        "selected_models.pt",
    ):
        assert (run_dir / name).exists(), name
    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["status"] == "COMPLETED"
    assert 0.0 <= metrics["selection_on_validation"]["test_accuracy_mean"] <= 1.0
    assert 0.0 <= metrics["candidates"][0]["bayes_error"] <= 0.5
