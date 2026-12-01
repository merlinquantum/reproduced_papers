"""Recompute the paper's hardware figures and stored simulation curves from raw data.

Inputs are the authors' files under ``<data_root>/multiphoton_qml_scaling/
authors_raw_data/`` (light156/MultiphoQML @ 555e9e5):

* ``experimental_raw_data/unitary_<run>/params_NNNN.npy``: per-epoch mesh parameters
  of the hardware unitary-learning runs, and ``target_unitary.npy`` (Fig. 3b).
* ``experimental_raw_data/unitary_<run>_second_round/output_phase_NNNN.npy``
  (Fig. S3).
* ``experimental_raw_data/metric_n=<n>_<t>/exp_data_test/step_NNN_{train,test}.npy``:
  measured ``sqrt(p)`` embeddings on the test set every 5 steps (``exp``) and the
  measured minibatch loss of every step (``loss``) (Fig. 4c, 4d, S5, S6).
* ``fig4/sim_all_logs.npy``: 100-seed simulation logs, rows ``[train_loss,
  test_loss, test_acc_percent, lr]`` per epoch (Fig. 4b, S7).
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import torch

from .metric_learning import pair_accuracy, pairwise_loss
from .photonics import clements_mode_pairs, mzi_mesh_unitary
from .safe_pickle import load_pickled_npy
from .unitary_learning import closeness_eq8, closeness_identity_permutation

logger = logging.getLogger(__name__)

RAW_DIRNAME = "authors_raw_data"


def _numbered_files(directory: Path, pattern: str) -> list[tuple[int, Path]]:
    regex = re.compile(pattern)
    found = []
    for path in directory.iterdir():
        match = regex.fullmatch(path.name)
        if match:
            found.append((int(match.group(1)), path))
    if not found:
        raise FileNotFoundError(f"no files matching {pattern} in {directory}")
    return sorted(found)


def unitary_hardware_curves(raw_dir: Path, run_name: str) -> dict[str, np.ndarray]:
    """Closeness per epoch of one hardware unitary-learning run (Fig. 3b).

    Returns both the authors' plotted metric (identity permutation) and Eq. 8.
    """
    run_dir = raw_dir / "experimental_raw_data" / f"unitary_{run_name}"
    target = torch.as_tensor(
        np.load(run_dir / "target_unitary.npy", allow_pickle=False)
    )
    pairs = clements_mode_pairs(5)
    epochs, identity, eq8 = [], [], []
    for epoch, path in _numbered_files(run_dir, r"params_(\d{4})\.npy"):
        params = torch.as_tensor(np.load(path, allow_pickle=False))
        composite = (
            mzi_mesh_unitary(5, pairs, params[10:], params[:10]) @ target
        ).numpy()
        epochs.append(epoch)
        identity.append(closeness_identity_permutation(composite))
        eq8.append(closeness_eq8(composite))
    return {
        "epoch": np.asarray(epochs),
        "closeness_identity_permutation": np.asarray(identity),
        "closeness_eq8": np.asarray(eq8),
        "target_unitary": target.numpy(),
    }


def unitary_second_round_curve(
    raw_dir: Path, run_name: str, first_round_epoch: int
) -> dict[str, np.ndarray]:
    """Full closeness ``1 - |tr(D W)|/5`` per second-round epoch (Fig. S3)."""
    first_dir = raw_dir / "experimental_raw_data" / f"unitary_{run_name}"
    second_dir = raw_dir / "experimental_raw_data" / f"unitary_{run_name}_second_round"
    target = torch.as_tensor(
        np.load(first_dir / "target_unitary.npy", allow_pickle=False)
    )
    params = torch.as_tensor(
        np.load(first_dir / f"params_{first_round_epoch:04d}.npy", allow_pickle=False)
    )
    composite = (
        mzi_mesh_unitary(5, clements_mode_pairs(5), params[10:], params[:10]) @ target
    ).numpy()
    epochs, closeness = [], []
    for epoch, path in _numbered_files(second_dir, r"output_phase_(\d{4})\.npy"):
        phases = np.load(path, allow_pickle=False)
        final = np.diag(np.exp(1j * phases)) @ composite
        epochs.append(epoch)
        closeness.append(float(1.0 - np.abs(np.trace(final)) / 5))
    return {"epoch": np.asarray(epochs), "closeness_full": np.asarray(closeness)}


def metric_hardware_curves(
    raw_dir: Path,
    run_name: str,
    test_labels: torch.Tensor,
    threshold: float,
    gram_steps: list[int],
) -> dict[str, np.ndarray]:
    """Measured train/test loss, test pair accuracy and Gram matrices (Fig. 4c, 4d).

    The test loss and accuracy are recomputed from the measured embeddings with the
    paper's loss; the training loss is the stored measured minibatch loss.
    """
    step_dir = (
        raw_dir / "experimental_raw_data" / f"metric_{run_name}" / "exp_data_test"
    )
    train_steps, train_loss = [], []
    for step, path in _numbered_files(step_dir, r"step_(\d{3})_train\.npy"):
        train_steps.append(step)
        train_loss.append(float(load_pickled_npy(path)["loss"]))
    test_steps, test_loss, test_accuracy, grams = [], [], [], {}
    for step, path in _numbered_files(step_dir, r"step_(\d{3})_test\.npy"):
        embeddings = torch.as_tensor(load_pickled_npy(path)["exp"], dtype=torch.float64)
        test_steps.append(step)
        test_loss.append(float(pairwise_loss(embeddings, test_labels, threshold)))
        test_accuracy.append(pair_accuracy(embeddings, test_labels, threshold))
        if step in gram_steps:
            grams[step] = (embeddings @ embeddings.T).numpy()
    missing = sorted(set(gram_steps) - set(grams))
    if missing:
        raise FileNotFoundError(f"run {run_name}: no test data at steps {missing}")
    return {
        "train_step": np.asarray(train_steps),
        "train_loss": np.asarray(train_loss),
        "test_step": np.asarray(test_steps),
        "test_loss": np.asarray(test_loss),
        "test_pair_accuracy": np.asarray(test_accuracy),
        "gram_steps": np.asarray(sorted(grams)),
        "gram_matrices": np.stack([grams[s] for s in sorted(grams)]),
    }


def simulation_log_summary(
    raw_dir: Path, horizon: int
) -> dict[str, dict[str, np.ndarray]]:
    """Mean and std of the stored 100-seed simulation logs (Fig. 4b, S7).

    Each seed's curve is padded with its last value up to ``horizon`` epochs, as the
    authors' ``tolerant_mean`` (``fig4/fig4b.py``) does.
    """
    logs = load_pickled_npy(raw_dir / "fig4" / "sim_all_logs.npy")
    summary = {}
    for key in sorted(logs):
        padded = []
        for curve in logs[key]:
            curve = np.asarray(curve)
            rows = curve[:horizon]
            if rows.shape[0] < horizon:
                rows = np.concatenate(
                    [rows, np.repeat(rows[-1:], horizon - rows.shape[0], axis=0)]
                )
            padded.append(rows)
        stacked = np.stack(padded)  # (seeds, horizon, 4)
        summary[key] = {
            "n_seeds": np.asarray(stacked.shape[0]),
            "test_loss_mean": stacked[:, :, 1].mean(axis=0),
            "test_loss_std": stacked[:, :, 1].std(axis=0),
            "test_acc_mean": stacked[:, :, 2].mean(axis=0),
            "test_acc_std": stacked[:, :, 2].std(axis=0),
            "train_loss_mean": stacked[:, :, 0].mean(axis=0),
            "epochs_run": np.asarray([len(c) - 1 for c in logs[key]]),
            "final_test_loss": stacked[:, -1, 1],
        }
    return summary
