"""Null control for the training + selection pipeline (lib.training).

Training and validation labels are permuted independently of the inputs; the
test labels are permuted too. With no signal, held-out errors must be ~50 % and the
validation-ranked selection must not produce a test error meaningfully below 50 %.
Small budget (L = 16, S = 4, 3 restarts x 1 round x 8 epochs).

Run from papers/QCS_quantum_sensing:
    ../../.venv/bin/python review/check_null_pipeline.py
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from lib.qubit_sensors import build_sensor  # noqa: E402
from lib.tasks import interval_task_1d  # noqa: E402
from lib.training import select_top_k, train_candidates  # noqa: E402

rng = np.random.default_rng(3)
torch.manual_seed(3)
task = interval_task_1d(6, 2000)
splits = {}
for name, x, y in (
    ("train", task.x_train, task.y_train),
    ("validation", task.x_val, task.y_val),
    ("test", task.x_test, task.y_test),
):
    splits[name] = (
        torch.tensor(x, dtype=torch.float64),
        torch.tensor(rng.permutation(y)),
    )
loader = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(*splits["train"]), batch_size=50, shuffle=True
)
model_cfg = {
    "sensor": "qcs",
    "num_qubits": 1,
    "num_layers": 16,
    "num_shots": 4,
    "entangling_gates": False,
    "entangling_preparation": False,
    "entangler_trainable": False,
}
init = np.random.default_rng(0)
cands, _ = train_candidates(
    lambda i: build_sensor(model_cfg, 1, 2, init),
    loader,
    splits,
    {
        "num_models": 3,
        "num_rounds": 1,
        "epochs_per_round": 8,
        "lr": 0.01,
        "reinit_post_processor_each_round": True,
    },
)
for c in cands:
    print({k: round(v, 4) if isinstance(v, float) else v for k, v in c.items()})
sel = select_top_k(cands, "validation_accuracy", 2)
print(
    f"validation-selected test error: {sel['test_error_percent_mean']:.2f} % (expect ~50; 1 s.e. ~0.6 pp)"
)
