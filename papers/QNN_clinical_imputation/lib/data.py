"""Dataset loading, train/test folds and MCAR masking (paper Sec. III A-B).

The real table is the processed MIMIC-III summary table of Shadbahr et al.
(Zenodo 10.5281/zenodo.8234032): 7,214 patients, 14 vital-sign statistics and
a binary ``outcome``. It is read from the shared data root and is never
written anywhere by this module. A synthetic table with the same layout is
available for tests and smoke runs.

Patient-level values must not be logged; callers log shapes and aggregates.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset

from runtime_lib.data_paths import resolve_data_root

DATASET_NAMES = ("mimic3_processed", "synthetic")
OUTCOME_COLUMN = "outcome"


@dataclass(frozen=True)
class Table:
    """A complete feature table with a binary outcome.

    Attributes
    ----------
    name : str
        Dataset identifier.
    feature_names : list[str]
        Column names of ``features``.
    features : numpy.ndarray
        Fully observed features, shape ``(rows, n_features)``.
    outcome : numpy.ndarray
        Binary labels, shape ``(rows,)``.
    """

    name: str
    feature_names: list[str]
    features: np.ndarray
    outcome: np.ndarray


@dataclass(frozen=True)
class Fold:
    """One train/test split with its MCAR masks.

    ``*_masked`` arrays hold ``NaN`` at masked entries; ``*_complete`` arrays
    hold the ground truth used only for scoring.
    """

    index: int
    feature_names: list[str]
    train_complete: np.ndarray
    test_complete: np.ndarray
    train_masked: np.ndarray
    test_masked: np.ndarray
    train_outcome: np.ndarray
    test_outcome: np.ndarray


def _synthetic_table(options: dict) -> Table:
    """Generate correlated Gaussian features with a logistic outcome."""
    rng = np.random.default_rng(options["seed"])
    n_rows, n_features = options["n_rows"], options["n_features"]
    mixing = rng.normal(size=(n_features, n_features)) / np.sqrt(n_features)
    features = rng.normal(size=(n_rows, n_features)) @ mixing
    features = features + rng.normal(size=n_features)
    weights = rng.normal(size=n_features)
    logits = (features - features.mean(axis=0)) @ weights - 1.0
    outcome = (rng.random(n_rows) < 1.0 / (1.0 + np.exp(-logits))).astype(np.int64)
    names = [f"feature_{index}" for index in range(n_features)]
    return Table("synthetic", names, features, outcome)


def load_table(cfg: dict) -> Table:
    """Load the dataset selected by ``cfg["dataset"]``.

    Parameters
    ----------
    cfg : dict
        Resolved configuration. ``dataset.name`` is ``"mimic3_processed"``
        (file ``<data_root>/<dataset.relative_path>``) or ``"synthetic"``
        (generated from ``dataset.synthetic``).

    Returns
    -------
    Table
        The complete table.

    Raises
    ------
    ValueError
        If the dataset name is unknown or the file contains missing values.
    FileNotFoundError
        If the real table is not present under the data root.
    """
    dataset_cfg = cfg["dataset"]
    name = dataset_cfg["name"]
    if name == "synthetic":
        return _synthetic_table(dataset_cfg["synthetic"])
    if name != "mimic3_processed":
        raise ValueError(f"dataset.name must be one of {DATASET_NAMES}, got {name!r}")
    data_root = resolve_data_root(cfg.get("data_root"))
    path = Path(data_root) / dataset_cfg["relative_path"]
    if not path.is_file():
        raise FileNotFoundError(
            f"Processed MIMIC-III table not found at {path}. Pass the shared data "
            "root with --data-root <repository>/data (absolute path) or set DATA_DIR; "
            "see README.md, section Data."
        )
    frame = pd.read_csv(path)
    if frame.isna().any().any():
        raise ValueError(
            f"{path} contains missing values; a complete table is expected"
        )
    feature_names = [column for column in frame.columns if column != OUTCOME_COLUMN]
    return Table(
        name,
        feature_names,
        frame[feature_names].to_numpy(dtype=np.float64),
        frame[OUTCOME_COLUMN].to_numpy(dtype=np.int64),
    )


def mcar_mask(
    shape: tuple[int, int], missing_rate: float, rng: np.random.Generator
) -> np.ndarray:
    """Draw an MCAR mask; ``True`` marks a masked (missing) entry.

    Every entry is masked independently with probability ``missing_rate``.

    Parameters
    ----------
    shape : tuple[int, int]
        Shape of the feature matrix.
    missing_rate : float
        Probability of masking an entry.
    rng : numpy.random.Generator
        Random generator.

    Returns
    -------
    numpy.ndarray
        Boolean mask of the given shape.
    """
    if not 0.0 <= missing_rate < 1.0:
        raise ValueError(f"missing_rate must be in [0, 1), got {missing_rate}")
    return rng.random(shape) < missing_rate


def make_folds(table: Table, dataset_cfg: dict, seed: int) -> list[Fold]:
    """Split the table and mask each split independently (paper Sec. III B).

    Parameters
    ----------
    table : Table
        Complete table.
    dataset_cfg : dict
        Keys ``n_folds`` and ``missing_rate``.
    seed : int
        Seed of the stratified split and of the masks.

    Returns
    -------
    list[Fold]
        One fold per train/test split.
    """
    splitter = StratifiedKFold(
        n_splits=dataset_cfg["n_folds"], shuffle=True, random_state=seed
    )
    folds = []
    for index, (train_rows, test_rows) in enumerate(
        splitter.split(table.features, table.outcome)
    ):
        rng = np.random.default_rng([seed, index])
        train_complete, test_complete = (
            table.features[train_rows],
            table.features[test_rows],
        )
        train_masked, test_masked = train_complete.copy(), test_complete.copy()
        train_masked[
            mcar_mask(train_complete.shape, dataset_cfg["missing_rate"], rng)
        ] = np.nan
        test_masked[
            mcar_mask(test_complete.shape, dataset_cfg["missing_rate"], rng)
        ] = np.nan
        folds.append(
            Fold(
                index=index,
                feature_names=table.feature_names,
                train_complete=train_complete,
                test_complete=test_complete,
                train_masked=train_masked,
                test_masked=test_masked,
                train_outcome=table.outcome[train_rows],
                test_outcome=table.outcome[test_rows],
            )
        )
    return folds


def build_dataloader(cfg: dict, split: str) -> DataLoader:
    """Return batches of the masked table for the first fold of ``cfg["seed"]``.

    Each batch is ``(masked_features, observed_mask, outcome)``; masked
    entries of ``masked_features`` are ``NaN``.

    Parameters
    ----------
    cfg : dict
        Resolved configuration with ``dataset`` and ``seed``.
    split : str
        ``"train"`` or ``"test"``.

    Returns
    -------
    torch.utils.data.DataLoader
        Loader with ``dataset.batch_size`` rows per batch.
    """
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    fold = make_folds(load_table(cfg), cfg["dataset"], cfg["seed"])[0]
    masked = fold.train_masked if split == "train" else fold.test_masked
    outcome = fold.train_outcome if split == "train" else fold.test_outcome
    features = torch.as_tensor(masked, dtype=torch.float64)
    dataset = TensorDataset(features, ~torch.isnan(features), torch.as_tensor(outcome))
    return DataLoader(dataset, batch_size=cfg["dataset"]["batch_size"], shuffle=False)
