"""Training phases, aggregation rules and an end-to-end run through the shared runtime."""

from __future__ import annotations

import json
import os
from copy import deepcopy
from pathlib import Path

import common
import pytest
import torch
from lib.data import FederatedData
from lib.federated import train_federated
from lib.models import build_model

from runtime_lib import run_from_project


def small_cfg(method, model_kind="qsnn", **channel):
    cfg = deepcopy(common.load_runtime_ready_config())
    cfg["data_root"] = str(common.REPO_ROOT / "data")
    cfg["federated"].update(method=method, num_devices=3)
    cfg["model"]["kind"] = model_kind
    cfg["training"].update(epochs=2, local_iterations=1)
    cfg["channel"].update(channel)
    return cfg


def run(cfg):
    data = FederatedData(cfg, 0)
    model = build_model(
        cfg["model"], data.num_features, data.num_classes, torch.float32
    )
    init = model.init_parameters(torch.Generator().manual_seed(11), cfg["model"])
    return init, train_federated(cfg, data, model, 0, torch.device("cpu"))


@common.requires_mnist
def test_untrained_groups_stay_at_init():
    init, outcome = run(small_cfg("vanilla_qfl", kind="ideal"))
    final = outcome["final_parameters"]
    assert torch.equal(final["pole"], torch.zeros(4))
    assert not torch.equal(final["angle"], init["angle"])
    _, outcome = run(small_cfg("slimqfl_pole", kind="ideal"))
    final = outcome["final_parameters"]
    assert torch.equal(final["angle"], init["angle"])
    assert not torch.equal(final["pole"], torch.zeros(4))


@common.requires_mnist
def test_algorithm2_blocks_update_when_angles_never_arrive():
    # u_whole = 40 at -20 dB: angle never decodes, pole (u_small = 4) mostly does.
    cfg = small_cfg(
        "slimqfl", kind="rayleigh", u_whole=40.0, small_payload_fraction=0.1
    )
    init, outcome = run(cfg)
    assert outcome["fraction_rounds_updated"] == 0.0
    assert torch.equal(outcome["final_parameters"]["pole"], torch.zeros(4))
    cfg["federated"]["aggregation"] = "per_group"
    _, outcome = run(cfg)
    assert outcome["history"]["receptions"]["angle"] == [0, 0]
    assert torch.equal(outcome["final_parameters"]["angle"], init["angle"])
    assert not torch.equal(outcome["final_parameters"]["pole"], torch.zeros(4))


@common.requires_mnist
def test_method_model_mismatch_is_rejected():
    with pytest.raises(ValueError):
        run(small_cfg("classical_fl", kind="ideal"))


@common.requires_mnist
def test_end_to_end_smoke_run_writes_contract_artifacts(tmp_path):
    original_cwd = Path.cwd()
    try:
        run_dir = run_from_project(
            common.PROJECT_DIR,
            ["--config", "configs/smoke_reduced.json", "--outdir", str(tmp_path)],
        )
    finally:
        os.chdir(original_cwd)
    for name in (
        "run.log",
        "run_status.json",
        "config_snapshot.json",
        "metrics.json",
        "final_parameters.pt",
    ):
        assert (run_dir / name).is_file(), name
    status = json.loads((run_dir / "run_status.json").read_text())
    assert status["status"] == "COMPLETED"
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert len(metrics["history"]["test_accuracy"]) == 3
