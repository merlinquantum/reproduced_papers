"""Photonic 4-class / binary gap: larger Monte Carlo (60 000 draws per seed) for the
QS plug-in Bayes rule; QCS (S = 1) plug-in Bayes is exact over shots. Both rules use
the same knowledge: outcome distributions of the training inputs (class mixtures),
equal priors. Run from papers/QCS_quantum_sensing."""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from check_photonic import mc_bayes, probs  # noqa: E402
from lib.merlin_sensors import build_merlin_sensor  # noqa: E402
from lib.tasks import logspirals_task  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]
SAMPLES = 60000
rng = np.random.default_rng(11)
tasks = {"binary": logspirals_task(6000, 2), "4class": logspirals_task(3000, 4)}
out = {}
for run in sorted(
    glob.glob(str(PAPER / "outdir/sweeps/p4_merlin_fig3_*/runs/*/run_*"))
):
    name = Path(run).parent.name
    cfg = json.loads(Path(run, "config_snapshot.json").read_text())
    task = tasks["binary" if name.startswith("binary") else "4class"]
    model = build_merlin_sensor(
        cfg["model"], 2, task.num_classes, np.random.default_rng(0)
    )
    model.load_state_dict(
        torch.load(Path(run, "selected_models.pt"), weights_only=True)[0]
    )
    p_tr, p_te = probs(model, task.x_train), probs(model, task.x_test)
    shots = cfg["model"]["num_shots"]
    if shots == 1:
        means = np.stack(
            [p_tr[task.y_train == c].mean(0) for c in range(task.num_classes)]
        )
        dec = means.argmax(0)
        out[name] = {
            "bayes": 100
            * (1 - np.sum(p_te * (dec[None] == task.y_test[:, None]), 1).mean()),
            "mc_se": 0.0,
            "n_test": int(len(task.y_test)),
            "selected_param_sha": None,
        }
    else:
        e, se = mc_bayes(
            p_tr, task.y_train, p_te, task.y_test, shots, task.num_classes, SAMPLES, rng
        )
        out[name] = {"bayes": e, "mc_se": se, "n_test": int(len(task.y_test))}
    out[name]["param_checksum"] = float(
        sum(
            v.double().abs().sum()
            for v in model.state_dict().values()
            if v.is_floating_point()
        )
    )
    print(name, out[name], flush=True)
for t, qcs, qs in (
    ("binary", "binary_merlin_qcs_L32_S1", "binary_merlin_qs_L1_S32"),
    ("4class", "4class_merlin_qcs_L64_S1", "4class_merlin_qs_L1_S64"),
):
    a = np.array([out[f"{qcs}_s{s}"]["bayes"] for s in range(3)])
    b = np.array([out[f"{qs}_s{s}"]["bayes"] for s in range(3)])
    se_b = np.array([out[f"{qs}_s{s}"]["mc_se"] for s in range(3)])
    d = b - a
    summ = {
        "qcs_mean": a.mean(),
        "qcs_std": a.std(ddof=1),
        "qs_mean": b.mean(),
        "qs_std": b.std(ddof=1),
        "gap_mean": d.mean(),
        "gap_seed_std": d.std(ddof=1),
        "gap_mc_se_of_mean": float(np.sqrt((se_b**2).sum()) / 3),
        "gap_se_of_mean_seed": d.std(ddof=1) / np.sqrt(3),
        "rule_threshold_sum_std": a.std(ddof=1) + b.std(ddof=1),
    }
    out[t + "_summary"] = summ
    print(t, summ, flush=True)
Path(__file__).with_name("reconcile_photonic.json").write_text(
    json.dumps(out, indent=1)
)
