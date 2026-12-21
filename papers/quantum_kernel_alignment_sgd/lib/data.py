"""Covariant dataset: CSV parsing, splits, and the Pegasos sample stream.

The two CSV files come from the authors' Zenodo archive (DOI
10.5281/zenodo.7804477). They have no header line: each row holds two features
per qubit followed by a label in {-1, +1}.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from runtime_lib.data_paths import resolve_data_root

DATASET_SUBDIRECTORY = Path("quantum_kernel_alignment_sgd") / "covariant"
SPLIT_NAMES = ("train", "validation", "test")


@dataclass(frozen=True)
class DataSplit:
    """Features and labels of one split.

    Attributes
    ----------
    features : numpy.ndarray
        Array of shape ``(num_rows, 2 * num_qubits)``.
    labels : numpy.ndarray
        Array of shape ``(num_rows,)`` with values in {-1, +1}.
    """

    features: np.ndarray
    labels: np.ndarray

    def __len__(self) -> int:
        return len(self.labels)


def resolve_dataset_path(cfg: dict) -> Path:
    """Return the path of the configured covariant CSV file.

    The data root follows the repository convention: ``cfg["data_root"]``
    (set by ``--data-root``), then the ``DATA_DIR`` environment variable, then
    ``<repo>/data``.

    Parameters
    ----------
    cfg : dict
        Resolved configuration. Uses ``cfg["dataset"]["file"]`` and the
        optional ``cfg["data_root"]``.

    Returns
    -------
    pathlib.Path
        Absolute path of the CSV file.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    """
    data_root = resolve_data_root(cfg.get("data_root"))
    path = data_root / DATASET_SUBDIRECTORY / cfg["dataset"]["file"]
    if not path.is_file():
        raise FileNotFoundError(
            f"Covariant dataset not found at {path}. See the README section "
            "'Data' for the download command."
        )
    return path


def load_covariant_csv(path: Path, num_qubits: int, drop_first_row: bool):
    """Parse one covariant CSV file.

    Parameters
    ----------
    path : pathlib.Path
        Headerless CSV file with ``2 * num_qubits`` features and one label.
    num_qubits : int
        Number of qubits the file was generated for.
    drop_first_row : bool
        The authors read the file with ``pandas.read_csv`` defaults, which
        consume the first data row as a header. ``True`` reproduces that.

    Returns
    -------
    tuple of numpy.ndarray
        ``(features, labels)`` in file order.

    Raises
    ------
    ValueError
        If a row has the wrong width or a label is not -1 or +1.
    """
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [[float(value) for value in row] for row in csv.reader(handle) if row]
    if drop_first_row:
        rows = rows[1:]
    table = np.asarray(rows, dtype=np.float64)
    expected_width = 2 * num_qubits + 1
    if table.ndim != 2 or table.shape[1] != expected_width:
        raise ValueError(
            f"{path.name}: expected {expected_width} columns for {num_qubits} "
            f"qubits, found shape {table.shape}"
        )
    labels = table[:, -1]
    if not np.all(np.isin(labels, (-1.0, 1.0))):
        raise ValueError(f"{path.name}: labels must be -1 or +1")
    return table[:, :-1], labels.astype(np.int64)


def load_splits(cfg: dict) -> dict[str, DataSplit]:
    """Load the configured file and cut it into train, validation and test.

    The test split is the last ``test_size`` rows (as in the authors'
    ``DriftingLambda``). The train split is the first ``train_size`` of the
    remaining rows, or all of them when ``train_size`` is null. The validation
    split is what is left; it is the pool used to tune the added baselines.

    Parameters
    ----------
    cfg : dict
        Resolved configuration with a ``dataset`` section holding ``file``,
        ``num_qubits``, ``drop_first_row``, ``test_size`` and ``train_size``.

    Returns
    -------
    dict of str to DataSplit
        Splits keyed by ``"train"``, ``"validation"`` and ``"test"``. A split
        may be empty.
    """
    dataset_cfg = cfg["dataset"]
    features, labels = load_covariant_csv(
        resolve_dataset_path(cfg),
        num_qubits=dataset_cfg["num_qubits"],
        drop_first_row=dataset_cfg["drop_first_row"],
    )
    test_size = dataset_cfg["test_size"]
    train_size = dataset_cfg["train_size"]
    num_rows = len(labels)
    num_non_test = num_rows - test_size
    if train_size is None:
        train_size = num_non_test
    if test_size < 0 or train_size < 1 or train_size > num_non_test:
        raise ValueError(
            f"Invalid split: {num_rows} rows, test_size={test_size}, "
            f"train_size={train_size}"
        )
    row_ranges = {
        "train": slice(0, train_size),
        "validation": slice(train_size, num_non_test),
        "test": slice(num_non_test, num_rows),
    }
    return {
        name: DataSplit(features[rows], labels[rows])
        for name, rows in row_ranges.items()
    }


def build_dataloader(cfg: dict, split: str) -> DataLoader:
    """Return a full-batch loader over one split.

    The Pegasos loop samples single rows itself (see `CovariantStream`), so the
    loader yields the whole split as one batch ``(features, labels)``.

    Parameters
    ----------
    cfg : dict
        Resolved configuration.
    split : str
        One of ``"train"``, ``"validation"`` or ``"test"``.

    Returns
    -------
    torch.utils.data.DataLoader
        Loader with a single batch.

    Raises
    ------
    ValueError
        If the split name is unknown or the split is empty.
    """
    if split not in SPLIT_NAMES:
        raise ValueError(f"Unknown split {split!r}; expected one of {SPLIT_NAMES}")
    data = load_splits(cfg)[split]
    if len(data) == 0:
        raise ValueError(f"Split {split!r} is empty for this configuration")
    dataset = TensorDataset(
        torch.from_numpy(data.features), torch.from_numpy(data.labels)
    )
    return DataLoader(dataset, batch_size=len(dataset), shuffle=False)


def structure_value(drift_cfg: dict, sample_count: int) -> float:
    """Return the structure parameter of the ``sample_count``-th drawn sample.

    The dataset is separable by the covariant kernel when the initial ``Ry``
    angle is ``pi / 2``. The authors emulate a drifting optimum by rotating the
    feature map with ``Ry(theta + pi/2 - structure)`` (their
    ``DriftingCovariantFeatureMap``), so the kernel is aligned exactly when
    ``theta = structure``. ``structure = initial_structure + sin(2 pi count /
    period)``; a null period gives stationary data.

    Parameters
    ----------
    drift_cfg : dict
        ``{"initial_structure": float, "period": int | None}``.
    sample_count : int
        1-based count of samples drawn so far, warm-start draws included.

    Returns
    -------
    float
        Structure parameter, equal to the optimal ``theta``.
    """
    period = drift_cfg["period"]
    if period is None:
        return float(drift_cfg["initial_structure"])
    return float(
        drift_cfg["initial_structure"] + math.sin(2 * math.pi * sample_count / period)
    )


class CovariantStream:
    """Draw training samples uniformly with replacement, one per Pegasos step.

    Parameters
    ----------
    train : DataSplit
        Rows to sample from.
    drift_cfg : dict
        Drift settings, see `structure_value`.
    rng : numpy.random.Generator
        Generator used for the row index.
    """

    def __init__(self, train: DataSplit, drift_cfg: dict, rng: np.random.Generator):
        self._train = train
        self._drift_cfg = drift_cfg
        self._rng = rng
        self.sample_count = 0

    def draw(self) -> tuple[np.ndarray, int, float]:
        """Return ``(features, label, structure)`` of the next sample."""
        self.sample_count += 1
        row = int(self._rng.integers(len(self._train)))
        return (
            self._train.features[row],
            int(self._train.labels[row]),
            structure_value(self._drift_cfg, self.sample_count),
        )
