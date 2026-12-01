"""Datasets: vowel formants (metric learning) and Haar-target tasks (unitary learning).

Data root: ``cfg["data_root"]`` (set by ``--data-root``), else the ``DATA_DIR``
environment variable, else ``<repo>/data``; files live in
``<data_root>/multiphoton_qml_scaling/``.

Vowel formants (``vowel_formants/vowel_data.npy``): 259 samples x 12 integer formant
frequencies (F1-F3 at four time points, Hz), 7 classes x 37 samples, class-contiguous
order ae, ah, aw, er, ih, iy, uw. The authors' preprocessing
(``metric_learning/process_dataset.py``) is one scalar min-max over the whole array
and a deterministic split: the first 26 samples of each class train, the last 11 test.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .photonics import REAL_DTYPE
from .safe_pickle import load_pickled_npy

PAPER_DATA_DIRNAME = "multiphoton_qml_scaling"
VOWEL_FILE = Path("vowel_formants") / "vowel_data.npy"
N_CLASSES = 7
SAMPLES_PER_CLASS = 37
TRAIN_PER_CLASS = 26  # round(37 * 0.7)
BATCH_PER_CLASS = 5
# Phase 05 learning-rate tuning: the first 21 of the authors' 26 training samples per
# class train, the last 5 validate (Fair Baseline Plan, LOG.md).
TUNING_TRAIN_PER_CLASS = 21


def paper_data_dir(cfg: dict) -> Path:
    """Resolve ``<data_root>/multiphoton_qml_scaling``.

    Raises
    ------
    FileNotFoundError
        If the directory does not exist.
    """
    root = cfg.get("data_root") or os.environ.get("DATA_DIR")
    if root is None:
        root = (
            next(
                p
                for p in Path(__file__).resolve().parents
                if (p / "runtime_lib").is_dir()
            )
            / "data"
        )
    directory = Path(root).expanduser().resolve() / PAPER_DATA_DIRNAME
    if not directory.is_dir():
        raise FileNotFoundError(f"paper data directory not found: {directory}")
    return directory


def verify_checksum(path: Path) -> str:
    """Check ``path`` against the ``SHA256SUMS`` file next to it; return the digest.

    Raises
    ------
    ValueError
        If the file is not listed or its digest differs.
    """
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    listed = {}
    for line in (path.parent / "SHA256SUMS").read_text().splitlines():
        if line.strip():
            expected, name = line.split(maxsplit=1)
            listed[name.lstrip("*").lstrip("./")] = expected
    if listed.get(path.name) != digest:
        raise ValueError(f"checksum mismatch or missing entry for {path}")
    return digest


def load_vowel_arrays(cfg: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load the raw vowel features and labels and verify the file checksum."""
    path = paper_data_dir(cfg) / VOWEL_FILE
    digest = verify_checksum(path)
    stored = load_pickled_npy(path)
    features = np.asarray(stored["data"], dtype=np.float64)
    labels = np.asarray(stored["labels"], dtype=np.int64)
    if (
        features.shape != (N_CLASSES * SAMPLES_PER_CLASS, 12)
        or np.bincount(labels).tolist() != [SAMPLES_PER_CLASS] * N_CLASSES
    ):
        raise ValueError(
            f"unexpected vowel data: features {features.shape}, counts {np.bincount(labels)}"
        )
    return features, labels, {"path": str(path), "sha256": digest}


def split_indices(cfg_dataset: dict) -> tuple[np.ndarray, np.ndarray]:
    """Class-balanced train/test indices, 26 / 11 per class.

    ``split = "authors"``: first 26 of each class train (the code's split).
    ``split = "random_balanced"``: a random 26/11 split per class from ``split_seed``
    (the text's "randomly split ... same sample number for all classes").
    ``split = "authors_validation"``: inside the authors' 26 training samples per class,
    the first 21 train and the last 5 are returned in the ``test`` position as a
    validation set; the authors' 11 test samples are not returned (Phase 05 tuning).
    Train indices are ordered class by class so position ``c * 26 + j`` is the
    ``j``-th training sample of class ``c``, as the authors' minibatch indexing assumes.
    """
    split = cfg_dataset["split"]
    train, test = [], []
    generator = (
        np.random.default_rng(cfg_dataset["split_seed"])
        if split == "random_balanced"
        else None
    )
    for label in range(N_CLASSES):
        positions = np.arange(SAMPLES_PER_CLASS)
        offset = label * SAMPLES_PER_CLASS
        if split == "authors_validation":
            train.extend(offset + positions[:TUNING_TRAIN_PER_CLASS])
            test.extend(offset + positions[TUNING_TRAIN_PER_CLASS:TRAIN_PER_CLASS])
            continue
        if split == "random_balanced":
            positions = generator.permutation(SAMPLES_PER_CLASS)
        elif split != "authors":
            raise ValueError(f"unknown split {split!r}")
        train.extend(offset + positions[:TRAIN_PER_CLASS])
        test.extend(offset + np.sort(positions[TRAIN_PER_CLASS:]))
    return np.asarray(train), np.asarray(test)


def scale_features(
    features: np.ndarray, train_index: np.ndarray, scaling: str
) -> np.ndarray:
    """Scalar min-max scaling.

    ``"global_minmax"``: min and max over all 259 samples (authors' code, includes the
    test set). ``"train_minmax"``: min and max over the training samples only.
    """
    if scaling == "global_minmax":
        reference = features
    elif scaling == "train_minmax":
        reference = features[train_index]
    else:
        raise ValueError(f"unknown scaling {scaling!r}")
    return (features - reference.min()) / (reference.max() - reference.min())


def vowel_splits(
    cfg: dict,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], dict]:
    """Return ``{"train_full", "test"}`` tensors and a dataset description."""
    cfg_dataset = cfg["dataset"]
    features, labels, provenance = load_vowel_arrays(cfg)
    train_index, test_index = split_indices(cfg_dataset)
    scaled = scale_features(features, train_index, cfg_dataset["scaling"])
    device = torch.device(cfg["device"])

    def tensors(index: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.as_tensor(scaled[index], dtype=REAL_DTYPE, device=device),
            torch.as_tensor(labels[index], dtype=torch.long, device=device),
        )

    description = {
        "name": "vowel_formants",
        "splits": {"train": int(train_index.size), "test": int(test_index.size)},
        "preprocessing": f"{cfg_dataset['scaling']} scalar min-max",
        "subset": f"split={cfg_dataset['split']}, split_seed={cfg_dataset.get('split_seed')}",
        **provenance,
    }
    return {
        "train_full": tensors(train_index),
        "test": tensors(test_index),
    }, description


class AuthorsMinibatches(Iterator):
    """Class-balanced minibatches drawn exactly as the authors' training loops.

    Each draw is ``next(iter(DataLoader(list(range(26)), batch_size=5,
    shuffle=True)))`` from the global torch RNG, and the batch takes those 5
    positions from every class, giving 35 samples. The per-class count (26 for the
    authors' split, 21 for ``authors_validation``) is read from the training labels.
    """

    def __init__(self, train_x: torch.Tensor, train_y: torch.Tensor) -> None:
        self.train_x = train_x
        self.train_y = train_y
        counts = torch.bincount(train_y.cpu(), minlength=N_CLASSES)
        if not bool((counts == counts[0]).all()):
            raise ValueError(f"training set is not class-balanced: {counts.tolist()}")
        self.per_class = int(counts[0])
        self.position_loader = DataLoader(
            list(range(self.per_class)), batch_size=BATCH_PER_CLASS, shuffle=True
        )

    def __next__(self) -> tuple[torch.Tensor, torch.Tensor]:
        positions = next(iter(self.position_loader)).tolist()
        index = [
            label * self.per_class + j for label in range(N_CLASSES) for j in positions
        ]
        return self.train_x[index], self.train_y[index]


def build_dataloader(cfg: dict, split: str):
    """Data interface shared by all experiments.

    Parameters
    ----------
    cfg : dict
        Resolved configuration; ``cfg["dataset"]["name"]`` selects the dataset.
    split : str
        For ``vowel_formants``: ``"train"`` (endless class-balanced minibatch
        iterator), ``"train_full"`` or ``"test"`` (one full-batch DataLoader). For
        ``haar_unitary_task``: ``"train"`` (DataLoader over the training Fock input
        occupations).

    Returns
    -------
    iterator or torch.utils.data.DataLoader
        Yields ``(features, labels)`` batches, or occupation tensors for the Haar task.

    Raises
    ------
    ValueError
        For an unknown dataset or split.
    """
    name = cfg["dataset"]["name"]
    if name == "vowel_formants":
        splits, _ = vowel_splits(cfg)
        if split == "train":
            return AuthorsMinibatches(*splits["train_full"])
        if split in splits:
            x, y = splits[split]
            return DataLoader(TensorDataset(x, y), batch_size=len(y), shuffle=False)
        raise ValueError(f"unknown split {split!r} for vowel_formants")
    if name == "haar_unitary_task":
        from .unitary_learning import training_inputs

        if split != "train":
            raise ValueError("haar_unitary_task only defines the 'train' split")
        occupations = torch.as_tensor(training_inputs(cfg["task"]), dtype=torch.long)
        return DataLoader(occupations, batch_size=len(occupations), shuffle=False)
    raise ValueError(f"unknown dataset {name!r}")
