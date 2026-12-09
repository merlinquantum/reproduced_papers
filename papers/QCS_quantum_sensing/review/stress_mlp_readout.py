"""What does the "MLP handicaps the QS by about 5 pp" control actually measure?

Fixed Ramsey QS of Fig. 3 (paper bias zeta = 3 pi / 4, L = 1, S = 32 binary /
S = 64 four-class). Only the classical post-processor changes:

  A. repository recipe: 2 hidden layers of width 10, Adam 1e-2, batch 50,
     2 rounds x 40 epochs with the MLP re-initialized between rounds;
  B. same width 10, 300 epochs, cosine-decayed learning rate;
  C. width 64, 300 epochs, cosine-decayed learning rate.

Shots are resampled every epoch, as in the repository. Each trained MLP is scored
exactly over shot noise: its decision on every count pattern is passed to
lib.count_bayes.expected_error, so the number is directly comparable to the
plug-in Bayes read-out (same evaluation, only the decision rule differs).
Selection is on the validation split; the test split is scored once.

Run from papers/QCS_quantum_sensing:
    ../../.venv/bin/python review/stress_mlp_readout.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from lib.count_bayes import bayes_decisions, count_patterns, expected_error  # noqa: E402
from lib.tasks import logspirals_task  # noqa: E402

torch.set_num_threads(2)


def ramsey_probs(x):
    p0 = np.cos(x - np.pi / 4) ** 2
    a, b = p0[:, 0], p0[:, 1]
    return np.stack([a * b, a * (1 - b), (1 - a) * b, (1 - a) * (1 - b)], axis=1)


def mlp(width, classes):
    return nn.Sequential(
        nn.Linear(4, width),
        nn.ReLU(),
        nn.Linear(width, width),
        nn.ReLU(),
        nn.Linear(width, classes),
    ).double()


def train(model, probs, labels, shots, rounds, epochs, lr, cosine, seed):
    gen = torch.Generator().manual_seed(seed)
    probs_t = torch.tensor(probs)
    labels_t = torch.tensor(labels)
    for round_index in range(rounds):
        if round_index > 0:
            for layer in model:
                if isinstance(layer, nn.Linear):
                    layer.reset_parameters()
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        steps_per_epoch = int(np.ceil(labels.size / 50))
        sched = (
            torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps_per_epoch)
            if cosine
            else None
        )
        for _ in range(epochs):
            freqs = (
                torch.distributions.Multinomial(shots, probs=probs_t).sample() / shots
            )  # fresh shots every epoch
            order = torch.randperm(labels.size, generator=gen)
            for start in range(0, labels.size, 50):
                batch = order[start : start + 50]
                opt.zero_grad()
                loss = nn.functional.cross_entropy(model(freqs[batch]), labels_t[batch])
                loss.backward()
                opt.step()
                if sched:
                    sched.step()
    return model


def exact_error(model, patterns, shots, probs, labels):
    with torch.no_grad():
        decisions = (
            model(torch.tensor(patterns / shots, dtype=torch.float64)).argmax(1).numpy()
        )
    return 100 * expected_error(patterns, decisions, probs, labels)


def main():
    out = {}
    for name, classes, shots in (("binary", 2, 32), ("4class", 4, 64)):
        task = logspirals_task(6000 if classes == 2 else 3000, num_classes=classes)
        p_train, p_val, p_test = (
            ramsey_probs(x) for x in (task.x_train, task.x_val, task.x_test)
        )
        patterns = count_patterns(4, shots)
        bayes_dec = bayes_decisions(patterns, p_train, task.y_train, classes)
        bayes_test = 100 * expected_error(patterns, bayes_dec, p_test, task.y_test)
        print(
            f"== {name} S={shots}: plug-in Bayes test {bayes_test:.2f} % ==", flush=True
        )
        out[name] = {"bayes_test": bayes_test}
        for recipe, width, rounds, epochs, cosine in (
            ("A_repo_w10_2x40", 10, 2, 40, False),
            ("B_w10_300_cosine", 10, 1, 300, True),
            ("C_w64_300_cosine", 64, 1, 300, True),
        ):
            rows = []
            for seed in range(3):
                torch.manual_seed(seed)
                start = time.time()
                model = train(
                    mlp(width, classes),
                    p_train,
                    task.y_train,
                    shots,
                    rounds,
                    epochs,
                    1e-2,
                    cosine,
                    seed,
                )
                rows.append(
                    {
                        "seed": seed,
                        "val": exact_error(model, patterns, shots, p_val, task.y_val),
                        "test": exact_error(
                            model, patterns, shots, p_test, task.y_test
                        ),
                        "seconds": time.time() - start,
                    }
                )
                print(
                    f"{recipe} seed {seed}: val {rows[-1]['val']:.2f} test {rows[-1]['test']:.2f} ({rows[-1]['seconds']:.0f}s)",
                    flush=True,
                )
            tests = np.array([r["test"] for r in rows])
            best = min(rows, key=lambda r: r["val"])
            out[name][recipe] = {
                "runs": rows,
                "test_mean": float(tests.mean()),
                "test_std": float(tests.std(ddof=1)),
                "val_selected_test": best["test"],
            }
            print(
                f"{recipe}: test mean {tests.mean():.2f} +- {tests.std(ddof=1):.2f}; val-selected {best['test']:.2f}",
                flush=True,
            )
    Path(__file__).with_name("stress_mlp_readout.json").write_text(
        json.dumps(out, indent=1)
    )


if __name__ == "__main__":
    main()
