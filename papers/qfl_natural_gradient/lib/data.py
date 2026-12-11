"""MNIST task data for the FQNGD reproduction (arXiv:2209.00564v1).

The paper uses full-MNIST subsets (digits {2,5} and {1,3,7}) and does not say
how a 28x28 image becomes the inputs of the tensor-product encoding. This module
makes that choice explicit and configurable (PCA or fixed area averaging) and
keeps all IDX parsing, splitting and client partitioning in one place.
"""

from __future__ import annotations

import gzip
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from runtime_lib.data_paths import resolve_data_root

logger = logging.getLogger(__name__)

PAPER_DATA_DIRNAME = "qfl_natural_gradient"
PROJECT_DIR = Path(__file__).resolve().parents[1]
_IDX_FILES = {
    "train": ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"),
    "test": ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"),
}
_IMAGE_MAGIC = 2051
_LABEL_MAGIC = 2049
SPLITS = ("train", "validation", "test")


@dataclass
class TaskData:
    """Tensors and client partition of one classification task.

    Attributes
    ----------
    features : dict[str, torch.Tensor]
        Per split (``train``, ``validation``, ``test``) array of shape
        ``(N, num_features)`` with values in [0, 1].
    labels : dict[str, torch.Tensor]
        Per split int64 labels in ``0..num_classes-1`` (sorted digit order).
    num_classes : int
        Number of classes.
    num_features : int
        Number of circuit inputs (one per qubit).
    client_indices : list[torch.Tensor]
        Row indices of ``features["train"]`` owned by each client.
    description : dict
        Counts and preprocessing summary for the run status file.
    """

    features: dict
    labels: dict
    num_classes: int
    num_features: int
    client_indices: list
    description: dict


def _read_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as handle:
        header = np.frombuffer(handle.read(16), dtype=">i4")
        magic, count, rows, cols = (int(v) for v in header)
        if magic != _IMAGE_MAGIC:
            raise ValueError(f"{path} has image magic {magic}, expected {_IMAGE_MAGIC}")
        pixels = np.frombuffer(handle.read(), dtype=np.uint8)
    return pixels.reshape(count, rows, cols)


def _read_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as handle:
        header = np.frombuffer(handle.read(8), dtype=">i4")
        magic, count = (int(v) for v in header)
        if magic != _LABEL_MAGIC:
            raise ValueError(f"{path} has label magic {magic}, expected {_LABEL_MAGIC}")
        labels = np.frombuffer(handle.read(), dtype=np.uint8)
    if labels.shape[0] != count:
        raise ValueError(f"{path} declares {count} labels but holds {labels.shape[0]}")
    return labels


def mnist_raw_dir(cfg: dict) -> Path:
    """Directory holding the four MNIST IDX archives.

    Parameters
    ----------
    cfg : dict
        Resolved configuration; ``data_root`` (set by the shared runtime from
        ``--data-root`` or ``DATA_DIR``) is honoured when present.

    Returns
    -------
    pathlib.Path
        ``<data_root>/qfl_natural_gradient/mnist/raw``.
    """
    root = resolve_data_root(cfg.get("data_root"), PROJECT_DIR)
    return root / PAPER_DATA_DIRNAME / "mnist" / "raw"


def _load_split(raw_dir: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    image_name, label_name = _IDX_FILES[split]
    for name in (image_name, label_name):
        if not (raw_dir / name).is_file():
            raise FileNotFoundError(
                f"Missing MNIST archive {raw_dir / name}; see the Data Acquisition "
                "Log in LOG.md for the re-acquisition command"
            )
    return _read_idx_images(raw_dir / image_name), _read_idx_labels(
        raw_dir / label_name
    )


def downsample_area(images: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    """Block-average images to a ``rows x cols`` grid.

    Parameters
    ----------
    images : numpy.ndarray
        Array ``(N, H, W)`` with ``H`` divisible by ``rows`` and ``W`` by ``cols``.
    grid : tuple[int, int]
        Target ``(rows, cols)``.

    Returns
    -------
    numpy.ndarray
        Array ``(N, rows * cols)`` of block means, row-major.

    Raises
    ------
    ValueError
        If the image sides are not divisible by the grid.
    """
    count, height, width = images.shape
    rows, cols = grid
    if height % rows != 0 or width % cols != 0:
        raise ValueError(
            f"Cannot block-average {height}x{width} images to {rows}x{cols}"
        )
    blocks = images.reshape(count, rows, height // rows, cols, width // cols)
    return blocks.mean(axis=(2, 4)).reshape(count, rows * cols)


def _select_classes(
    images: np.ndarray, labels: np.ndarray, classes: list[int]
) -> tuple[np.ndarray, torch.Tensor]:
    keep = np.isin(labels, classes)
    remap = {digit: index for index, digit in enumerate(sorted(classes))}
    mapped = np.array([remap[int(v)] for v in labels[keep]], dtype=np.int64)
    return images[keep], torch.from_numpy(mapped)


def _fit_pca_scaler(train_pixels: torch.Tensor, num_features: int):
    """PCA basis plus min-max bounds fitted on the training pool only.

    The basis comes from the eigendecomposition of the 784x784 covariance (far
    lighter than an SVD of the pixel matrix). Each component's sign is fixed so
    its largest-magnitude loading is positive, because a sign flip would turn a
    min-max scaled feature ``u`` into ``1 - u`` and change the encoding.
    """
    mean = train_pixels.mean(dim=0, keepdim=True)
    centered = train_pixels - mean
    covariance = (centered.T @ centered).double() / centered.shape[0]
    _, eigenvectors = torch.linalg.eigh(covariance)
    basis = (
        eigenvectors[:, -num_features:].flip(-1).T.contiguous().float()
    )  # (k, 784), descending variance
    anchor = basis.abs().argmax(dim=1)
    signs = torch.sign(basis[torch.arange(basis.shape[0]), anchor])
    basis = basis * signs[:, None]
    projected = centered @ basis.T
    return mean, basis, projected.min(dim=0).values, projected.max(dim=0).values


def build_task(cfg: dict, seed: int) -> TaskData:
    """Build the task tensors and the IID client partition for one seed.

    The validation split, the client partition and the PCA fit depend on
    ``seed`` only, so every optimizer run with the same seed sees identical data.

    Parameters
    ----------
    cfg : dict
        Resolved configuration with ``dataset`` and ``federated`` sections.
    seed : int
        Seed for the validation split and the client partition.

    Returns
    -------
    TaskData
        Features in [0, 1], labels, and per-client training indices.

    Raises
    ------
    KeyError
        If a required config key is missing.
    ValueError
        If the reduction method is unknown or inconsistent with the qubit count.
    """
    dataset_cfg = cfg["dataset"]
    classes = list(dataset_cfg["classes"])
    reduction = dataset_cfg["reduction"]
    validation_fraction = float(dataset_cfg["validation_fraction"])
    num_clients = int(cfg["federated"]["num_clients"])
    dtype = torch.float64
    raw_dir = mnist_raw_dir(cfg)

    train_images, train_labels = _select_classes(
        *_load_split(raw_dir, "train"), classes
    )
    test_images, test_labels = _select_classes(*_load_split(raw_dir, "test"), classes)
    full_counts = {
        "train": int(train_labels.shape[0]),
        "test": int(test_labels.shape[0]),
    }

    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(train_labels.shape[0], generator=generator)
    max_train = dataset_cfg["max_train_samples"]
    if max_train is not None:
        order = order[: int(max_train)]
    num_validation = int(round(validation_fraction * order.shape[0]))
    validation_rows, train_rows = order[:num_validation], order[num_validation:]
    max_test = dataset_cfg["max_test_samples"]
    test_rows = torch.arange(test_labels.shape[0])
    if max_test is not None:
        test_rows = torch.randperm(test_labels.shape[0], generator=generator)[
            : int(max_test)
        ]

    def pixels(images: np.ndarray, rows: torch.Tensor) -> torch.Tensor:
        subset = images[rows.numpy()].astype(np.float32) / 255.0
        return torch.from_numpy(subset)

    method = reduction["method"]
    if method == "pca":
        num_features = int(reduction["num_features"])
        flat = {
            "train": pixels(train_images, train_rows).reshape(-1, 784),
            "validation": pixels(train_images, validation_rows).reshape(-1, 784),
            "test": pixels(test_images, test_rows).reshape(-1, 784),
        }
        mean, basis, low, high = _fit_pca_scaler(flat["train"], num_features)
        span = (high - low).clamp_min(1e-12)
        features = {
            name: (((values - mean) @ basis.T - low) / span).clamp(0.0, 1.0)
            for name, values in flat.items()
        }
        preprocessing = (
            f"pixels/255, PCA({num_features}) fitted on the training pool, "
            "min-max scaled to [0,1] with training bounds, clipped"
        )
    elif method == "area":
        grid = tuple(int(v) for v in reduction["grid"])
        num_features = grid[0] * grid[1]
        features = {
            "train": torch.from_numpy(
                downsample_area(
                    train_images[train_rows.numpy()].astype(np.float32) / 255.0, grid
                )
            ),
            "validation": torch.from_numpy(
                downsample_area(
                    train_images[validation_rows.numpy()].astype(np.float32) / 255.0,
                    grid,
                )
            ),
            "test": torch.from_numpy(
                downsample_area(
                    test_images[test_rows.numpy()].astype(np.float32) / 255.0, grid
                )
            ),
        }
        preprocessing = f"pixels/255, area average to {grid[0]}x{grid[1]} (row-major)"
    else:
        raise ValueError(
            f"Unknown dataset.reduction.method '{method}'; use 'pca' or 'area'"
        )

    labels = {
        "train": train_labels[train_rows],
        "validation": train_labels[validation_rows],
        "test": test_labels[test_rows],
    }
    features = {name: values.to(dtype) for name, values in features.items()}

    # IID partition: the paper gives every client the same amount of data.
    shuffled = torch.randperm(labels["train"].shape[0], generator=generator)
    client_indices = [
        chunk.clone() for chunk in torch.tensor_split(shuffled, num_clients)
    ]
    description = {
        "classes": classes,
        "full_counts": full_counts,
        "used_counts": {name: int(labels[name].shape[0]) for name in SPLITS},
        "client_sizes": [int(chunk.shape[0]) for chunk in client_indices],
        "preprocessing": preprocessing,
    }
    logger.info("DATASET_BUILT | %s", description)
    return TaskData(
        features=features,
        labels=labels,
        num_classes=len(classes),
        num_features=num_features,
        client_indices=client_indices,
        description=description,
    )


def build_dataloader(cfg: dict, split: str) -> DataLoader:
    """Batch iterator over one split of the configured task.

    Parameters
    ----------
    cfg : dict
        Resolved configuration; ``cfg["seed"]`` seeds the splits.
    split : str
        ``"train"``, ``"validation"`` or ``"test"``.

    Returns
    -------
    torch.utils.data.DataLoader
        Batches ``(features, labels)`` of size ``dataset.batch_size``; the
        training split is shuffled.

    Raises
    ------
    ValueError
        If ``split`` is not one of the three split names.
    """
    if split not in SPLITS:
        raise ValueError(f"Unknown split '{split}'; use one of {SPLITS}")
    task = build_task(cfg, cfg["seed"])
    dataset = TensorDataset(task.features[split], task.labels[split])
    return DataLoader(
        dataset,
        batch_size=int(cfg["dataset"]["batch_size"]),
        shuffle=(split == "train"),
    )
