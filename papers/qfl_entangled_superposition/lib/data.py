"""MNIST 4x4 data pipeline and Dirichlet federated partition.

The paper (Sec. VI-A) uses MNIST reduced to 4x4 by inter-area interpolation,
classes 0-3 only, with Dirichlet-distributed non-IID device data (Fig. 3).
Parsing of the raw IDX archives is kept in this module.
"""

from __future__ import annotations

import gzip
import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from runtime_lib.data_paths import resolve_data_root

logger = logging.getLogger(__name__)

PAPER_DATA_DIRNAME = "qfl_entangled_superposition"
_IDX_FILES = {
    "train": ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"),
    "test": ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"),
}
_IMAGE_MAGIC = 2051
_LABEL_MAGIC = 2049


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


def downsample_area(images: np.ndarray, size: int) -> np.ndarray:
    """Downsample square images to ``size`` x ``size`` by block averaging.

    Inter-area interpolation with an integer scale factor equals the mean over
    non-overlapping blocks. For 28x28 MNIST and a 4x4 target each block is 7x7.

    Parameters
    ----------
    images : numpy.ndarray
        Array of shape ``(N, H, W)`` with ``H == W`` divisible by ``size``.
    size : int
        Target side length.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(N, size, size)`` with block-mean pixel values.

    Raises
    ------
    ValueError
        If the image side is not divisible by ``size``.
    """
    count, height, width = images.shape
    if height != width or height % size != 0:
        raise ValueError(
            f"Cannot block-average {height}x{width} images to {size}x{size}"
        )
    block = height // size
    return images.reshape(count, size, block, size, block).mean(axis=(2, 4))


def resolve_mnist_dir(cfg: dict) -> Path:
    """Return the directory holding the MNIST IDX archives for this paper.

    Parameters
    ----------
    cfg : dict
        Resolved configuration; ``cfg["data_root"]`` (set by the shared runtime
        from ``--data-root`` / ``DATA_DIR``) takes precedence over
        ``cfg["dataset"]["root"]``.

    Returns
    -------
    pathlib.Path
        ``<data_root>/qfl_entangled_superposition/mnist/raw``.

    Raises
    ------
    FileNotFoundError
        If the directory does not exist.
    """
    preferred = cfg.get("data_root") or cfg["dataset"]["root"]
    mnist_dir = resolve_data_root(preferred) / PAPER_DATA_DIRNAME / "mnist" / "raw"
    if not mnist_dir.is_dir():
        raise FileNotFoundError(
            f"MNIST archives not found at {mnist_dir}; see README 'Data' section."
        )
    return mnist_dir


def load_mnist_split(cfg: dict, source_split: str) -> tuple[np.ndarray, np.ndarray]:
    """Load one MNIST split, keep the configured classes and downsample.

    Parameters
    ----------
    cfg : dict
        Resolved configuration. Uses ``dataset.classes`` and
        ``dataset.image_size``.
    source_split : str
        ``"train"`` (60000 images) or ``"test"`` (10000 images).

    Returns
    -------
    tuple of numpy.ndarray
        Images ``(N, size, size)`` scaled to ``[0, 1]`` and int64 labels
        remapped to ``0..C-1`` in the order of ``dataset.classes``.
    """
    dataset_cfg = cfg["dataset"]
    image_file, label_file = _IDX_FILES[source_split]
    mnist_dir = resolve_mnist_dir(cfg)
    images = _read_idx_images(mnist_dir / image_file)
    labels = _read_idx_labels(mnist_dir / label_file)

    classes = list(dataset_cfg["classes"])
    keep = np.isin(labels, classes)
    images, labels = images[keep], labels[keep]
    label_map = {digit: index for index, digit in enumerate(classes)}
    remapped = np.vectorize(label_map.__getitem__)(labels).astype(np.int64)
    pixels = downsample_area(
        images.astype(np.float64) / 255.0, dataset_cfg["image_size"]
    )
    return pixels, remapped


def dirichlet_device_partition(
    labels: np.ndarray,
    num_devices: int,
    samples_per_device: int,
    alpha: float,
    num_classes: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Draw disjoint per-device sample indices with Dirichlet label skew.

    Each device draws class proportions ``q_k ~ Dirichlet(alpha * 1_C)`` and
    then takes ``samples_per_device`` samples, class counts following
    ``Multinomial(samples_per_device, q_k)``. Small ``alpha`` gives non-IID
    devices; large ``alpha`` approaches IID (paper Fig. 3). The paper gives no
    recipe beyond citing the Dirichlet concentration, so this is our choice.

    Parameters
    ----------
    labels : numpy.ndarray
        Pool labels remapped to ``0..C-1``.
    num_devices : int
        Number of devices ``N``.
    samples_per_device : int
        Fixed number of samples per device (128 in the paper).
    alpha : float
        Dirichlet concentration.
    num_classes : int
        Number of classes ``C``.
    rng : numpy.random.Generator
        Source of randomness.

    Returns
    -------
    list of numpy.ndarray
        One index array per device, pairwise disjoint.

    Raises
    ------
    ValueError
        If a class pool is too small for the requested draw.
    """
    pools = {
        c: list(rng.permutation(np.flatnonzero(labels == c)))
        for c in range(num_classes)
    }
    device_indices: list[np.ndarray] = []
    for _ in range(num_devices):
        proportions = rng.dirichlet(alpha * np.ones(num_classes))
        counts = rng.multinomial(samples_per_device, proportions)
        chosen: list[int] = []
        for class_id, count in enumerate(counts):
            if count > len(pools[class_id]):
                raise ValueError(
                    f"Class {class_id} pool exhausted: need {count}, have {len(pools[class_id])}"
                )
            chosen.extend(pools[class_id][:count])
            pools[class_id] = pools[class_id][count:]
        device_indices.append(np.array(chosen, dtype=np.int64))
    return device_indices


class FederatedMnist:
    """Container for device, validation and test tensors of one seed.

    Attributes
    ----------
    devices : list of tuple of torch.Tensor
        ``(images, labels)`` for each device; images have shape ``(128, 4, 4)``.
    validation, test : tuple of torch.Tensor
        Held-out ``(images, labels)``. Validation is carved from the training
        pool and is disjoint from every device; test is the MNIST test split.
    """

    def __init__(self, cfg: dict, seed: int):
        dataset_cfg = cfg["dataset"]
        rng = np.random.default_rng(seed)
        pool_images, pool_labels = load_mnist_split(cfg, "train")
        test_images, test_labels = load_mnist_split(cfg, "test")
        num_classes = len(dataset_cfg["classes"])

        order = rng.permutation(pool_labels.shape[0])
        validation_size = dataset_cfg["validation_size"]
        validation_index = order[:validation_size]
        remaining = order[validation_size:]
        remaining_labels = pool_labels[remaining]

        partition = dirichlet_device_partition(
            remaining_labels,
            dataset_cfg["num_devices"],
            dataset_cfg["samples_per_device"],
            dataset_cfg["dirichlet_alpha"],
            num_classes,
            rng,
        )
        self.devices = [
            (
                torch.from_numpy(pool_images[remaining[idx]]),
                torch.from_numpy(pool_labels[remaining[idx]]),
            )
            for idx in partition
        ]
        self.validation = (
            torch.from_numpy(pool_images[validation_index]),
            torch.from_numpy(pool_labels[validation_index]),
        )
        self.test = (torch.from_numpy(test_images), torch.from_numpy(test_labels))
        self.num_classes = num_classes
        logger.info(
            "DATASET_READY | devices=%d | samples_per_device=%d | validation=%d | test=%d",
            len(self.devices),
            dataset_cfg["samples_per_device"],
            self.validation[1].shape[0],
            self.test[1].shape[0],
        )


def build_dataloader(cfg: dict, split: str, seed: int | None = None) -> DataLoader:
    """Return a DataLoader over one split of the federated MNIST data.

    Parameters
    ----------
    cfg : dict
        Resolved configuration.
    split : str
        ``"train"`` (union of all device data), ``"validation"`` or ``"test"``.
    seed : int | None
        Seed for the partition. Default value is None, meaning ``cfg["seed"]``.

    Returns
    -------
    torch.utils.data.DataLoader
        Loader yielding ``(images, labels)`` with images of shape
        ``(batch, size, size)``.

    Raises
    ------
    ValueError
        If ``split`` is not one of the supported names.
    """
    data = FederatedMnist(cfg, cfg["seed"] if seed is None else seed)
    if split == "train":
        images = torch.cat([x for x, _ in data.devices])
        labels = torch.cat([y for _, y in data.devices])
    elif split == "validation":
        images, labels = data.validation
    elif split == "test":
        images, labels = data.test
    else:
        raise ValueError(f"Unknown split '{split}'; expected train, validation or test")
    return DataLoader(
        TensorDataset(images, labels),
        batch_size=cfg["dataset"]["batch_size"],
        shuffle=(split == "train"),
    )
