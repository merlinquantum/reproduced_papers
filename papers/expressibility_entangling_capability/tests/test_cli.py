from __future__ import annotations

import json

import pytest
from common import build_project_cli_parser, load_runtime_ready_config


def test_cli_help_exits_cleanly():
    parser, _ = build_project_cli_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["--help"])
    assert exc.value.code == 0


def test_cli_parses_paper_flags():
    parser, _ = build_project_cli_parser()
    args = parser.parse_args(
        [
            "--circuit-ids",
            "1",
            "9",
            "nn",
            "--n-qubits",
            "4",
            "6",
            "--layers",
            "1",
            "2",
            "--n-sample-pairs",
            "100",
            "5000",
            "--seeds",
            "0",
            "1",
            "--haar-reference",
            "bin_center_density",
        ]
    )
    assert args.circuit_ids == ["1", "9", "nn"]
    assert args.n_qubits == [4, 6]
    assert args.layers == [1, 2]
    assert args.n_sample_pairs == [100, 5000]
    assert args.seeds == [0, 1]
    assert args.haar_reference == "bin_center_density"


def test_train_and_evaluate_writes_evidence(tmp_path):
    from lib import runner as paper_runner

    cfg = load_runtime_ready_config()
    cfg["circuits"]["ids"] = ["1", "9"]
    cfg["descriptors"]["n_sample_pairs"] = [50]
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    paper_runner.train_and_evaluate(cfg, run_dir)

    for name in (
        "run.log",
        "run_status.json",
        "config_snapshot.json",
        "metrics.json",
        "histograms.npz",
    ):
        assert (run_dir / name).exists(), name
    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["status"] == "COMPLETED"
    metrics = json.loads((run_dir / "metrics.json").read_text())
    by_circuit = {record["circuit"]: record for record in metrics["records"]}
    assert by_circuit["1"]["entangling_capability"] == pytest.approx(0.0, abs=1e-12)
    assert by_circuit["9"]["entangling_capability"] == pytest.approx(1.0, abs=1e-12)
    assert by_circuit["9"]["n_parameters"] == 4
