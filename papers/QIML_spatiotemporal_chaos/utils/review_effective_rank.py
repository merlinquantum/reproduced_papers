"""Local Jacobian rank of the QCBM and photonic Born-machine priors (review 2026-12-09).

QCBM (10 qubits, 8 layers, 240 angles): singular values of d p / d theta for
1,024 outcome probabilities at three N(0, 1) initialisations and one
U(-pi, pi) initialisation, at several relative tolerances.

Photonic (13 modes, 5 photons, UNBUNCHED, 156 phases): rank for the 1,287
outcome probabilities and for the 1,024 pooled bins, and the number of phases
with exactly zero gradient, at three seeds.

Local rank at random points says nothing about which distributions are
reachable globally.

Usage (from the paper folder)::

    python utils/review_effective_rank.py [--out results/review/effective_rank.json]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import review_common
import torch
from lib.prior_merlin import PhotonicBornMachine
from lib.qcbm import born_probabilities


def qcbm_ranks(theta):
    jacobian = torch.autograd.functional.jacobian(
        lambda t: born_probabilities(t, 10, 8), theta
    ).numpy()
    singular = np.linalg.svd(jacobian, compute_uv=False)
    return {
        "rank_by_relative_tol": {
            str(tol): int(np.sum(singular > tol * singular[0]))
            for tol in (1e-12, 1e-8, 1e-4, 1e-2)
        },
        "zero_columns": int(np.sum(np.abs(jacobian).max(0) < 1e-14)),
        "singular_values_200_204_205_210": singular[[200, 204, 205, 210]].tolist(),
        "singular_min": float(singular[-1]),
        "singular_max": float(singular[0]),
    }


def photonic_ranks(seed):
    machine = PhotonicBornMachine(13, 5, 1024, "unbunched", seed)
    params = [p for p in machine.layer.parameters() if p.requires_grad]
    outcomes = machine.outcome_probabilities()
    jacobian = np.zeros((outcomes.numel(), sum(p.numel() for p in params)))
    for index in range(outcomes.numel()):
        grads = torch.autograd.grad(
            outcomes[index], params, retain_graph=True, allow_unused=True
        )
        jacobian[index] = torch.cat(
            [
                (g if g is not None else torch.zeros_like(p)).reshape(-1)
                for g, p in zip(grads, params)
            ]
        ).numpy()
    singular = np.linalg.svd(jacobian, compute_uv=False)
    binned = np.linalg.svd((jacobian.T @ machine.pooling.numpy()).T, compute_uv=False)
    tols = (1e-10, 1e-6, 1e-3)
    return {
        "n_params": int(jacobian.shape[1]),
        "rank_outcomes_by_relative_tol": {
            str(t): int(np.sum(singular > t * singular[0])) for t in tols
        },
        "rank_binned_1024_by_relative_tol": {
            str(t): int(np.sum(binned > t * binned[0])) for t in tols
        },
        "zero_gradient_params": int(np.sum(np.abs(jacobian).max(0) < 1e-14)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out", type=Path, default=review_common.REVIEW_OUT / "effective_rank.json"
    )
    args = parser.parse_args()
    logging.disable(logging.INFO)
    report = {"qcbm": {}, "photonic": {}}
    for seed in (0, 1, 2):
        theta = torch.randn(
            240, generator=torch.Generator().manual_seed(seed), dtype=torch.float64
        )
        report["qcbm"][f"normal_seed{seed}"] = qcbm_ranks(theta)
    theta = torch.empty(240, dtype=torch.float64).uniform_(
        -np.pi, np.pi, generator=torch.Generator().manual_seed(5)
    )
    report["qcbm"]["uniform_seed5"] = qcbm_ranks(theta)
    for seed in (0, 1, 2):
        report["photonic"][f"seed{seed}"] = photonic_ranks(seed)
    print(report)
    review_common.write_json(report, args.out)


if __name__ == "__main__":
    main()
