"""Mini-MNIST data pipeline and Dirichlet federated partition.

The paper never names its dataset. Following its parent paper SlimQFL
(arXiv 2207.10221, ref. [24]) we use "mini-MNIST": MNIST classes 0-3 reduced
by inter-area interpolation, here to 4x4 (16 pixels) by default or 4x2
(8 pixels) for the literal one-RX-RY-pair-per-qubit reading of Fig. 1.

Parsing of the raw IDX archives is kept in this module. The IDX reader, the
block-mean downsampling and the Dirichlet partition are adapted from
``papers/qfl_entangled_superposition/lib/data.py``.

The data root comes from the shared runtime: ``--data-root`` or the
``DATA_DIR`` environment variable, defaulting to ``<repo>/data``. Files are
expected at ``<data_root>/sqfl_satellite_ground/mnist/raw/``.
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

PAPER_DATA_DIRNAME = "sqfl_satellite_ground"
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


def downsample_area(images: np.ndarray, height: int, width: int) -> np.ndarray:
    """Downsample images to ``height`` x ``width`` by block averaging.

    Inter-area interpolation with integer scale factors equals the mean over
    non-overlapping blocks: 28x28 -> 4x4 uses 7x7 blocks, 28x28 -> 4x2 uses
    7x14 blocks.

    Parameters
    ----------
    images : numpy.ndarray
        Array of shape ``(N, H, W)``.
    height, width : int
        Target shape; ``H`` and ``W`` must be divisible by them.

    Returns
    -------
    numpy.ndarray
        Array of shape ``(N, height, width)`` with block-mean values.

    Raises
    ------
    ValueError
        If the image shape is not divisible by the target shape.
    """
    count, source_height, source_width = images.shape
    if source_height % height or source_width % width:
        raise ValueError(
            f"Cannot block-average {source_height}x{source_width} images to "
            f"{height}x{width}"
        )
    block_h, block_w = source_height // height, source_width // width
    return images.reshape(count, height, block_h, width, block_w).mean(axis=(2, 4))


def resolve_mnist_dir(cfg: dict) -> Path:
    """Return the directory holding the MNIST IDX archives for this paper.

    Parameters
    ----------
    cfg : dict
        Resolved configuration. ``cfg["data_root"]`` is set by the shared
        runtime from ``--data-root`` or ``DATA_DIR``.

    Returns
    -------
    pathlib.Path
        ``<data_root>/sqfl_satellite_ground/mnist/raw``.

    Raises
    ------
    FileNotFoundError
        If the directory does not exist.
    """
    mnist_dir = (
        resolve_data_root(cfg.get("data_root")) / PAPER_DATA_DIRNAME / "mnist" / "raw"
    )
    if not mnist_dir.is_dir():
        raise FileNotFoundError(
            f"MNIST archives not found at {mnist_dir}; see the README 'Data' section."
        )
    return mnist_dir


def load_mnist_split(cfg: dict, source_split: str) -> tuple[np.ndarray, np.ndarray]:
    """Load one MNIST split, keep the configured classes and downsample.

    Parameters
    ----------
    cfg : dict
        Resolved configuration. Uses ``dataset.classes`` and
        ``dataset.image_shape``.
    source_split : str
        ``"train"`` (60000 images) or ``"test"`` (10000 images).

    Returns
    -------
    tuple of numpy.ndarray
        Images ``(N, height, width)`` in ``[0, 1]`` and int64 labels remapped
        to ``0..C-1`` in the order of ``dataset.classes``.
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
    height, width = dataset_cfg["image_shape"]
    pixels = downsample_area(images.astype(np.float64) / 255.0, height, width)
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

    Each device draws class proportions ``q_n ~ Dirichlet(alpha * 1_C)`` and
    takes ``samples_per_device`` samples with class counts
    ``Multinomial(samples_per_device, q_n)``. Small ``alpha`` gives non-IID
    devices; large ``alpha`` approaches IID (paper Fig. 6, citing [43]).

    Parameters
    ----------
    labels : numpy.ndarray
        Pool labels remapped to ``0..C-1``.
    num_devices : int
        Number of devices ``N``.
    samples_per_device : int
        Fixed number of samples per device.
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


class FederatedMiniMnist:
    """Device, validation and test tensors for one seed.

    The partition depends only on the seed and the dataset section, so every
    method run with the same seed sees identical device data (paired seeds).

    Attributes
    ----------
    devices : list of tuple of torch.Tensor
        ``(features, labels)`` per device; features have shape
        ``(samples_per_device, height * width)``, row-major pixels.
    validation, test : tuple of torch.Tensor
        Held-out ``(features, labels)``. Validation is carved from the MNIST
        training pool and is disjoint from every device; test is the MNIST test
        split restricted to the selected classes.
    num_features, num_classes : int
        Input dimension and number of classes.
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

        partition = dirichlet_device_partition(
            pool_labels[remaining],
            dataset_cfg["num_devices"],
            dataset_cfg["samples_per_device"],
            dataset_cfg["dirichlet_alpha"],
            num_classes,
            rng,
        )

        def as_tensors(images: np.ndarray, labels: np.ndarray):
            features = torch.from_numpy(images.reshape(images.shape[0], -1).copy())
            return features, torch.from_numpy(labels.copy())

        self.devices = [
            as_tensors(pool_images[remaining[idx]], pool_labels[remaining[idx]])
            for idx in partition
        ]
        self.validation = as_tensors(
            pool_images[validation_index], pool_labels[validation_index]
        )
        self.test = as_tensors(test_images, test_labels)
        self.num_features = int(self.test[0].shape[1])
        self.num_classes = num_classes
        class_counts = [
            np.bincount(labels.numpy(), minlength=num_classes).tolist()
            for _, labels in self.devices
        ]
        logger.info(
            "DATASET_READY | devices=%d | samples_per_device=%d | features=%d | "
            "validation=%d | test=%d | alpha=%s | device_class_counts=%s",
            len(self.devices),
            dataset_cfg["samples_per_device"],
            self.num_features,
            self.validation[1].shape[0],
            self.test[1].shape[0],
            dataset_cfg["dirichlet_alpha"],
            class_counts,
        )


def build_dataloader(cfg: dict, split: str, seed: int | None = None) -> DataLoader:
    """Return a DataLoader over one split of the federated mini-MNIST data.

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
        Loader yielding ``(features, labels)`` with features of shape
        ``(batch, height * width)``.

    Raises
    ------
    ValueError
        If ``split`` is not one of the supported names.
    """
    data = FederatedMiniMnist(cfg, cfg["seed"] if seed is None else seed)
    if split == "train":
        features = torch.cat([x for x, _ in data.devices])
        labels = torch.cat([y for _, y in data.devices])
    elif split == "validation":
        features, labels = data.validation
    elif split == "test":
        features, labels = data.test
    else:
        raise ValueError(f"Unknown split '{split}'; expected train, validation or test")
    return DataLoader(
        TensorDataset(features, labels),
        batch_size=cfg["dataset"]["batch_size"],
        shuffle=(split == "train"),
    )
