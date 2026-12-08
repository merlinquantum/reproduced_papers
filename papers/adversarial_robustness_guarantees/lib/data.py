"""Datasets: MNIST 0/1 with PCA (Fig. 2d) and random product states (Fig. 2c).

Data location
-------------
MNIST is read from ``<data_root>/adversarial_robustness_guarantees/mnist/MNIST/raw``
(gzipped IDX files, torchvision layout). ``data_root`` comes from the shared
runtime (``--data-root`` flag, then the ``DATA_DIR`` environment variable,
then ``<repo>/data``); see ``runtime_lib/data_paths.py``.

Both datasets go through :func:`build_dataloader`, which yields
``(inputs, labels)`` batches:

``mnist_pca``
    ``inputs`` are real angles of shape ``(B, n)`` for angle encoding (Eq. 3);
    ``labels`` are ``+1`` for digit ``positive_digit`` and ``-1`` otherwise.
``haar_product``
    ``inputs`` are complex single-qubit states of shape ``(B, n, 2)`` drawn
    from the Haar measure on each qubit (the "randomly generated product
    states" of the Methods); ``labels`` are zeros because the universal attack
    target is the flipped model prediction, not a data label.
"""

from __future__ import annotations

import gzip
import logging
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader, TensorDataset

from .statevector import haar_states

logger = logging.getLogger(__name__)

PAPER_NAME = "adversarial_robustness_guarantees"
ENV_DATA_ROOT = "DATA_DIR"
FEATURE_SCALINGS = ("per_component_minmax", "global_minmax", "standardise")
FEATURE_PLACEMENTS = ("pc1_on_measured", "reversed")
_IDX_FILES = {
    "train": ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"),
    "test": ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"),
}


def resolve_data_root(cfg: dict) -> Path:
    """Return the shared data root from ``cfg['data_root']`` or ``DATA_DIR``.

    Raises
    ------
    KeyError
        If neither is set.
    """
    root = cfg.get("data_root") or os.environ.get(ENV_DATA_ROOT)
    if not root:
        raise KeyError(
            "Set cfg['data_root'] (--data-root) or the DATA_DIR environment variable"
        )
    return Path(root).expanduser().resolve()


def _read_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as handle:
        raw = handle.read()
    magic = int.from_bytes(raw[:4], "big")
    n_dims = magic & 0xFF
    shape = [int.from_bytes(raw[4 + 4 * i : 8 + 4 * i], "big") for i in range(n_dims)]
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * n_dims).reshape(shape)


def load_mnist_split(data_root: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Load raw MNIST images ``(N, 28, 28)`` and labels ``(N,)`` for ``train`` or ``test``.

    Raises
    ------
    FileNotFoundError
        If the IDX files are missing (see the README, Data, for the download).
    """
    raw_dir = data_root / PAPER_NAME / "mnist" / "MNIST" / "raw"
    image_file, label_file = _IDX_FILES[split]
    images_path, labels_path = raw_dir / image_file, raw_dir / label_file
    for path in (images_path, labels_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing MNIST file {path}; see the README's Data section for the download"
            )
    return _read_idx(images_path), _read_idx(labels_path)


def mnist_pca_splits(cfg: dict) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Build MNIST two-digit PCA angle features for train, validation and test.

    Preprocessing (Fig. 2d; scaling and placement are our assumptions):
    pixels divided by 255, PCA to ``n_qubits`` components fitted on
    the training split, scores mapped to ``[0, angle_max]`` with training
    statistics (test and validation values clipped), then assigned to qubits.

    ``data.feature_scaling``:

    ``"per_component_minmax"``
        Each component min-max scaled on its own (main E10 setting).
    ``"global_minmax"``
        One min and max over all components, so the angle spread keeps the
        PCA variance ratios (PC1 spans the widest range).
    ``"standardise"``
        Each component z-scored, ``[-3 sigma, +3 sigma]`` mapped to the range.

    ``data.feature_placement``:

    ``"pc1_on_measured"``
        Component ``k`` on qubit ``k``: PC1 shares qubit 0 with ``Z_0``.
    ``"reversed"``
        Component ``k`` on qubit ``n - 1 - k``: PC1 on the qubit farthest
        from the measured qubit along the brickwork chain.

    Parameters
    ----------
    cfg : dict
        Resolved config with top-level ``n_qubits`` and ``data`` keys
        ``digits``, ``angle_max``, ``feature_scaling``, ``feature_placement``,
        ``validation_fraction``.

    Returns
    -------
    dict
        Split name to ``(angles (N, n) float64, labels (N,) float64 in {-1, +1})``.
    """
    data_cfg = cfg["data"]
    negative_digit, positive_digit = data_cfg["digits"]
    n_components = int(cfg["n_qubits"])
    angle_max = float(data_cfg["angle_max"])
    feature_scaling = data_cfg["feature_scaling"]
    feature_placement = data_cfg["feature_placement"]
    if feature_scaling not in FEATURE_SCALINGS:
        raise ValueError(
            f"Unknown data.feature_scaling '{feature_scaling}'; expected one of {FEATURE_SCALINGS}"
        )
    if feature_placement not in FEATURE_PLACEMENTS:
        raise ValueError(
            f"Unknown data.feature_placement '{feature_placement}'; expected one of {FEATURE_PLACEMENTS}"
        )
    data_root = resolve_data_root(cfg)

    def select(split: str) -> tuple[np.ndarray, np.ndarray]:
        images, labels = load_mnist_split(data_root, split)
        mask = (labels == negative_digit) | (labels == positive_digit)
        flat = images[mask].reshape(int(mask.sum()), -1).astype(np.float64) / 255.0
        signs = np.where(labels[mask] == positive_digit, 1.0, -1.0)
        return flat, signs

    train_x, train_y = select("train")
    test_x, test_y = select("test")
    shuffle = np.random.default_rng(int(cfg["seed"])).permutation(len(train_x))
    n_validation = int(round(float(data_cfg["validation_fraction"]) * len(train_x)))
    validation_index, train_index = shuffle[:n_validation], shuffle[n_validation:]

    pca = PCA(n_components=n_components, random_state=int(cfg["seed"]))
    train_scores = pca.fit_transform(train_x[train_index])
    if feature_scaling == "per_component_minmax":
        low, high = train_scores.min(0), train_scores.max(0)
    elif feature_scaling == "global_minmax":
        low = np.full(n_components, train_scores.min())
        high = np.full(n_components, train_scores.max())
    else:  # standardise
        mean, std = train_scores.mean(0), train_scores.std(0)
        low, high = mean - 3.0 * std, mean + 3.0 * std
    # Column k of the angle matrix is the angle on qubit k.
    qubit_order = (
        np.arange(n_components)
        if feature_placement == "pc1_on_measured"
        else np.arange(n_components)[::-1]
    )

    def to_angles(scores: np.ndarray) -> np.ndarray:
        scaled = np.clip((scores - low) / (high - low), 0.0, 1.0) * angle_max
        return np.ascontiguousarray(scaled[:, qubit_order])

    splits = {
        "train": (to_angles(train_scores), train_y[train_index]),
        "validation": (
            to_angles(pca.transform(train_x[validation_index])),
            train_y[validation_index],
        ),
        "test": (to_angles(pca.transform(test_x)), test_y),
    }
    logger.info(
        "MNIST digits %s vs %s, PCA %d components (explained variance %.4f, scaling %s, placement %s): train %d, validation %d, test %d",
        negative_digit,
        positive_digit,
        n_components,
        float(pca.explained_variance_ratio_.sum()),
        feature_scaling,
        feature_placement,
        len(splits["train"][0]),
        len(splits["validation"][0]),
        len(splits["test"][0]),
    )
    return {
        name: (torch.from_numpy(features), torch.from_numpy(labels))
        for name, (features, labels) in splits.items()
    }


def haar_product_split(
    n_qubits: int, n_samples: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random product states: each qubit an independent Haar-random pure state.

    Returns
    -------
    tuple
        ``(states (N, n, 2) complex128, labels (N,) zeros)``.
    """
    generator = torch.Generator().manual_seed(seed)
    states = haar_states((n_samples, n_qubits), 2, generator)
    return states, torch.zeros(n_samples, dtype=torch.float64)


def build_dataset(cfg: dict, split: str) -> TensorDataset:
    """Return the dataset for ``split`` according to ``cfg['data']['kind']``.

    Raises
    ------
    ValueError
        If the kind or split is unknown.
    """
    data_cfg = cfg["data"]
    kind = data_cfg["kind"]
    if kind == "mnist_pca":
        splits = mnist_pca_splits(cfg)
        if split not in splits:
            raise ValueError(f"Unknown split '{split}' for mnist_pca")
        return TensorDataset(*splits[split])
    if kind == "haar_product":
        sizes = {"train": data_cfg["train_size"], "test": data_cfg["test_size"]}
        if split not in sizes:
            raise ValueError(f"Unknown split '{split}' for haar_product")
        split_offset = {"train": 0, "test": 1}[split]
        return TensorDataset(
            *haar_product_split(
                int(cfg["n_qubits"]),
                int(sizes[split]),
                int(cfg["seed"]) * 2 + split_offset,
            )
        )
    raise ValueError(f"Unknown data kind '{kind}'")


def build_dataloader(cfg: dict, split: str) -> DataLoader:
    """Return a shuffled (train) or ordered (other splits) loader for ``split``."""
    dataset = build_dataset(cfg, split)
    generator = torch.Generator().manual_seed(int(cfg["seed"]))
    return DataLoader(
        dataset,
        batch_size=int(cfg["data"]["batch_size"]),
        shuffle=split == "train",
        generator=generator,
    )
