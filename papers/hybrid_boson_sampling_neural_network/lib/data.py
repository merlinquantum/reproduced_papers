"""Datasets and train/test splits, following the authors' ``data_loader.py``.

The four datasets live under ``<data_root>/hybrid_boson_sampling_neural_network/``
(see ``LOG.md``, Data Acquisition Log). Splits reproduce the reference code at
commit 4d425bf exactly:

- UCI datasets (Ionosphere, Spambase): min-max normalisation over the whole
  dataset, then ``sklearn.model_selection.train_test_split`` of all indices with
  ``test_size`` and ``random_state = seed_base + repetition`` (unstratified).
- MNIST-like datasets: pixels / 255; ``n_train = N - int(N * test_portion)``
  indices drawn from the official training set and ``int(N * test_portion)``
  from the official test set, both with ``np.random.RandomState(seed_base +
  repetition)`` (train draw first).
"""

from __future__ import annotations

import gzip
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split

PAPER_DATA_DIRNAME = "hybrid_boson_sampling_neural_network"
UCI_DATASETS = ("ionosphere", "spambase")
IMAGE_DATASETS = ("mnist", "fashion_mnist")
DATASETS = UCI_DATASETS + IMAGE_DATASETS


@dataclass(frozen=True)
class SplitData:
    """One train/test split of a dataset.

    Attributes
    ----------
    name : str
        Dataset name.
    repetition : int
        Repetition index ``jj`` of the reference code.
    x_train, x_test : torch.Tensor
        Normalised features, shape ``(n, d_raw)``.
    y_train, y_test : torch.Tensor
        Integer labels (Ionosphere keeps the reference labels -1 / +1).
    train_indices, test_indices : numpy.ndarray
        Indices into the source arrays (for UCI both index the full dataset;
        for images they index the official train and test sets).
    """

    name: str
    repetition: int
    x_train: torch.Tensor
    x_test: torch.Tensor
    y_train: torch.Tensor
    y_test: torch.Tensor
    train_indices: np.ndarray
    test_indices: np.ndarray

    @property
    def n_features(self) -> int:
        return int(self.x_train.shape[1])

    @property
    def n_classes(self) -> int:
        return int(torch.unique(torch.cat([self.y_train, self.y_test])).numel())


def resolve_dataset_root(cfg: dict) -> Path:
    """Return ``<data_root>/hybrid_boson_sampling_neural_network``.

    The data root comes from ``cfg['data_root']`` (``--data-root``; defaults.json
    sets ``../../data``), else the ``DATA_DIR`` environment variable. A relative
    root is resolved against the paper folder, as the shared runtime does.
    """
    data_root = cfg.get("data_root") or os.environ.get("DATA_DIR")
    if data_root is None:
        raise KeyError("Missing data root: set 'data_root' (--data-root) or DATA_DIR")
    root_path = Path(data_root)
    if not root_path.is_absolute():
        root_path = (Path(__file__).resolve().parents[1] / root_path).resolve()
    root = root_path / PAPER_DATA_DIRNAME
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root not found: {root}")
    return root


def _minmax_ionosphere(features: np.ndarray) -> np.ndarray:
    # Reference: (x - min) / (max - min + 1e-8) per feature (Attribute2 is constant 0).
    mins = features.min(axis=0)
    maxs = features.max(axis=0)
    return (features - mins) / (maxs - mins + 1e-8)


def _minmax_spambase(features: np.ndarray) -> np.ndarray:
    # Reference: exact min-max per feature, constant features set to 0.
    mins = features.min(axis=0)
    spans = features.max(axis=0) - mins
    safe = np.where(spans > 0, spans, 1.0)
    return np.where(spans > 0, (features - mins) / safe, 0.0)


def load_ionosphere(root: Path) -> tuple[np.ndarray, np.ndarray]:
    """Ionosphere (UCI id 52): 351 x 34, labels g -> +1, b -> -1."""
    path = root / "ionosphere" / "data.csv"
    rows = np.genfromtxt(path, delimiter=",", skip_header=1, dtype=str)
    features = rows[:, :-1].astype(np.float32).astype(np.float64)
    labels = np.where(rows[:, -1] == "g", 1, -1).astype(np.int64)
    if set(np.unique(rows[:, -1])) != {"g", "b"}:
        raise ValueError(f"Unexpected Ionosphere labels in {path}")
    return _minmax_ionosphere(features), labels


def load_spambase(root: Path) -> tuple[np.ndarray, np.ndarray]:
    """Spambase (OpenML data 44 v1): 4601 x 57, labels 0 / 1, in ARFF row order."""
    from scipy.io import arff

    records, meta = arff.loadarff(root / "spambase" / "spambase.arff")
    names = meta.names()
    if names[-1] != "class":
        raise ValueError("Spambase ARFF: last attribute must be 'class'")
    features = np.stack([records[name] for name in names[:-1]], axis=1)
    # The reference casts to float32 before normalising.
    features = features.astype(np.float32).astype(np.float64)
    labels = np.array([int(value) for value in records["class"]], dtype=np.int64)
    return _minmax_spambase(features), labels


def _read_idx_gz(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as handle:
        content = handle.read()
    magic = int.from_bytes(content[2:4], "big")
    n_dims = magic & 0xFF
    shape = [
        int.from_bytes(content[4 + 4 * i : 8 + 4 * i], "big") for i in range(n_dims)
    ]
    return np.frombuffer(content, dtype=np.uint8, offset=4 + 4 * n_dims).reshape(shape)


def load_image_dataset(
    root: Path, name: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Official train/test arrays of MNIST or Fashion-MNIST, flattened and / 255."""
    if name == "mnist":
        with np.load(root / "mnist" / "mnist.npz") as archive:
            x_train, y_train = archive["x_train"], archive["y_train"]
            x_test, y_test = archive["x_test"], archive["y_test"]
    elif name == "fashion_mnist":
        folder = root / "fashion_mnist"
        x_train = _read_idx_gz(folder / "train-images-idx3-ubyte.gz")
        y_train = _read_idx_gz(folder / "train-labels-idx1-ubyte.gz")
        x_test = _read_idx_gz(folder / "t10k-images-idx3-ubyte.gz")
        y_test = _read_idx_gz(folder / "t10k-labels-idx1-ubyte.gz")
    else:
        raise ValueError(f"Not an image dataset: {name!r}")

    def flatten(images: np.ndarray) -> np.ndarray:
        return images.reshape(images.shape[0], -1).astype(np.float32) / 255.0

    return (
        flatten(x_train),
        flatten(x_test),
        y_train.astype(np.int64),
        y_test.astype(np.int64),
    )


def make_split(cfg: dict, repetition: int) -> SplitData:
    """Build the split for one repetition, exactly as the reference code does.

    Parameters
    ----------
    cfg : dict
        Resolved configuration with a ``dataset`` section (``name``,
        ``test_portion``, ``seed_base``, and ``n_samples`` for image datasets).
    repetition : int
        Repetition index ``jj``.

    Returns
    -------
    SplitData
        Train and test tensors (float64) and the source indices.
    """
    dataset_cfg = cfg["dataset"]
    name = dataset_cfg["name"]
    if name not in DATASETS:
        raise ValueError(f"dataset.name must be one of {DATASETS}, got {name!r}")
    test_portion = float(dataset_cfg["test_portion"])
    seed = int(dataset_cfg["seed_base"]) + int(repetition)
    root = resolve_dataset_root(cfg)

    if name in UCI_DATASETS:
        features, labels = (
            load_ionosphere(root) if name == "ionosphere" else load_spambase(root)
        )
        all_indices = np.arange(len(features), dtype=np.int64)
        n_samples = dataset_cfg.get("n_samples")
        if n_samples not in (None, len(features)):
            raise ValueError(
                f"{name}: the paper uses the whole dataset; n_samples must be null"
            )
        train_idx, test_idx = train_test_split(
            all_indices, test_size=test_portion, random_state=seed, stratify=None
        )
        x_train, x_test = features[train_idx], features[test_idx]
        y_train, y_test = labels[train_idx], labels[test_idx]
    else:
        n_samples = int(dataset_cfg["n_samples"])
        x_pool_train, x_pool_test, y_pool_train, y_pool_test = load_image_dataset(
            root, name
        )
        n_test = int(n_samples * test_portion)
        n_train = n_samples - n_test
        rng = np.random.RandomState(seed)
        train_idx = rng.choice(
            np.arange(len(x_pool_train)), size=n_train, replace=False
        )
        test_idx = rng.choice(np.arange(len(x_pool_test)), size=n_test, replace=False)
        x_train, x_test = x_pool_train[train_idx], x_pool_test[test_idx]
        y_train, y_test = y_pool_train[train_idx], y_pool_test[test_idx]

    return SplitData(
        name=name,
        repetition=int(repetition),
        x_train=torch.as_tensor(np.asarray(x_train, dtype=np.float64)),
        x_test=torch.as_tensor(np.asarray(x_test, dtype=np.float64)),
        y_train=torch.as_tensor(np.asarray(y_train, dtype=np.int64)),
        y_test=torch.as_tensor(np.asarray(y_test, dtype=np.int64)),
        train_indices=np.asarray(train_idx, dtype=np.int64),
        test_indices=np.asarray(test_idx, dtype=np.int64),
    )


def build_dataloader(cfg: dict, split: str, repetition: int = 0):
    """Return a one-batch loader for the requested split.

    The method is trained full-batch (one optimizer step per epoch on the whole
    training Gram matrix), so a "loader" yields a single ``(x, y)`` batch.

    Parameters
    ----------
    cfg : dict
        Resolved configuration.
    split : {"train", "test"}
        Which part of the split to return.
    repetition : int
        Repetition index. Default value is 0.
    """
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    data = make_split(cfg, repetition)
    batch = (
        (data.x_train, data.y_train) if split == "train" else (data.x_test, data.y_test)
    )
    return [batch]


__all__ = [
    "DATASETS",
    "IMAGE_DATASETS",
    "UCI_DATASETS",
    "SplitData",
    "build_dataloader",
    "make_split",
    "resolve_dataset_root",
]
