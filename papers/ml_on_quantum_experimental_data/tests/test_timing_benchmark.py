"""Phase 05: the wall-clock benchmark runs end to end on tiny data."""

import copy
import json
from pathlib import Path

from lib import experiments

PAPER_DIR = Path(__file__).resolve().parents[1]


def test_timing_benchmark_runs_end_to_end(tmp_path):
    cfg = json.loads((PAPER_DIR / "configs/defaults.json").read_text())
    cfg = copy.deepcopy(cfg)
    cfg["data"]["cache"] = False
    cfg["data"]["spt"].update(n_qubits=6, n_per_phase=4, n_snapshots=20)
    cfg["n_train_per_phase"] = 2
    cfg["timing"] = {
        "repeats": 1,
        "cases": ["z2z2"],
        "instances": [0],
        "regression_seed": 0,
        "regression_n_train": 10,
        "regression_ridge": 0.0125,
        "data_points": 2,
        "photonic_angle_error": 0.035,
    }
    metrics, identity = experiments.run_timing_benchmark(cfg, tmp_path)
    assert set(metrics["classification_seconds"]["z2z2"]) == {
        "shadow_kernel_pca_svm",
        "pauli_linear_svm",
        "pauli_rbf_svm",
        "sop_threshold",
    }
    assert set(metrics["data_generation_seconds_per_point"]) == {
        "qubit_noise_model",
        "photonic_merlin",
    }
    assert all(v > 0 for v in metrics["regression_seconds"].values())
    json.dumps(metrics)
