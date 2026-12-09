"""Checks of the Phase 4 MerLin adaptation (2 photons, 4 modes, FOCK/PNR).

1. Probability conservation and outcome count (10 Fock states, no postselection).
2. Harmonic content of the photonic QS (L = 1) in one input: a single-qubit
   Ramsey fringe has only the e^{+-2iu} harmonic; two photons that can bunch in a
   sensing mode also produce e^{+-4iu}. Any nonzero 4u weight means the photonic
   "conventional" sensor is a two-photon (NOON-like) probe, not a qubit Ramsey.
3. Bayes read-out of the stored photonic models (selected_models.pt of the Phase 4
   sweep): exact for the QCS (S = 1, 10 outcomes); for the QS (S = 32 / 64,
   10 outcomes, ~10^8-10^9 count patterns) a Monte Carlo estimate of the plug-in
   Bayes rule's test error (rule from all training inputs, 6 000 sampled test draws).

Run from papers/QCS_quantum_sensing:
    ../../.venv/bin/python review/check_photonic.py
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from lib.merlin_sensors import build_merlin_sensor  # noqa: E402
from lib.tasks import logspirals_task  # noqa: E402

PAPER = Path(__file__).resolve().parents[1]


def probs(model, x):
    with torch.no_grad():
        return np.concatenate(
            [
                model.joint_probabilities(torch.tensor(x[i : i + 3000])).numpy()
                for i in range(0, len(x), 3000)
            ]
        )


def mc_bayes(train_p, train_y, test_p, test_y, shots, classes, samples, rng):
    log_train = np.log(np.clip(train_p, 1e-300, None))
    idx = rng.integers(0, len(test_y), samples)
    counts = np.array(
        [rng.multinomial(shots, test_p[i] / test_p[i].sum()) for i in idx]
    )
    wrong = 0
    for s in range(0, samples, 300):
        ll = counts[s : s + 300] @ log_train.T
        post = np.stack(
            [logsumexp(ll[:, train_y == c], axis=1) for c in range(classes)], 1
        )
        wrong += np.sum(post.argmax(1) != test_y[idx[s : s + 300]])
    e = wrong / samples
    return 100 * e, 100 * np.sqrt(e * (1 - e) / samples)


def main():
    rng = np.random.default_rng(5)
    tasks = {
        "binary": logspirals_task(6000, 2),
        "4class": logspirals_task(3000, 4),
    }
    out = {}
    for run in sorted(
        glob.glob(str(PAPER / "outdir/sweeps/p4_merlin_fig3_*/runs/*/run_*"))
    ):
        name = Path(run).parent.name
        cfg = json.loads(Path(run, "config_snapshot.json").read_text())
        metrics = json.loads(Path(run, "metrics.json").read_text())
        task = tasks["binary" if name.startswith("binary") else "4class"]
        model = build_merlin_sensor(
            cfg["model"], 2, task.num_classes, np.random.default_rng(0)
        )
        state = torch.load(Path(run, "selected_models.pt"), weights_only=True)[0]
        model.load_state_dict(state)
        p_train, p_test = probs(model, task.x_train), probs(model, task.x_test)
        record = {
            "outcomes": int(p_train.shape[1]),
            "max_abs_sum_minus_1": float(np.abs(p_train.sum(1) - 1).max()),
            "mlp_test_error_selected": 100
            * (
                1
                - metrics["candidates"][
                    metrics["selection_on_validation"]["candidate_indices"][0]
                ]["test_accuracy"]
            ),
        }
        shots = cfg["model"]["num_shots"]
        if shots == 1:
            means = np.stack(
                [p_train[task.y_train == c].mean(0) for c in range(task.num_classes)]
            )
            decision = means.argmax(0)  # equal class priors
            correct = np.sum(
                p_test * (decision[None, :] == task.y_test[:, None]), axis=1
            )
            record["bayes_test_error"] = 100 * (1 - correct.mean())
        else:
            err, se = mc_bayes(
                p_train,
                task.y_train,
                p_test,
                task.y_test,
                shots,
                task.num_classes,
                6000,
                rng,
            )
            record["bayes_test_error_mc"] = [err, se]
            if name.endswith("s0"):
                # harmonic content in u_x at fixed u_y, L = 1 QS
                grid = np.linspace(0, np.pi, 64, endpoint=False)
                x = np.stack([grid, np.full_like(grid, 0.2)], 1)
                spectrum = np.abs(np.fft.rfft(probs(model, x), axis=0)) / len(grid)
                # rfft index k corresponds to e^{i 2 k u} over a period pi in u
                record["harmonic_weight_2u"] = float(spectrum[1].max())
                record["harmonic_weight_4u"] = float(spectrum[2].max())
                record["harmonic_weight_6u_plus"] = float(spectrum[3:].max())
        out[name] = record
        print(name, json.dumps(record), flush=True)
    Path(__file__).with_name("check_photonic.json").write_text(
        json.dumps(out, indent=1)
    )


if __name__ == "__main__":
    main()
