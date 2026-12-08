"""Datasets for the SlimQFL reproduction: mini-MNIST and Medical MNIST (paper Sec. 5.1).

- mini-MNIST: MNIST classes {0, 1, 2, 3}, 28x28 downscaled by 1/7 with
  inter-area interpolation, i.e. exact 7x7 block means -> 4x4 = 16 pixels in
  [0, 1]. Test set = all 4,157 test images of those classes (Table 3).
- Medical MNIST (apolanco3225): AbdomenCT (label 0) vs HeadCT (label 1), 64x64
  grayscale -> 16x16 block means -> 4x4. The paper's 7,000/3,000 per-class
  split procedure is not stated; we draw it once with ``dataset.split_seed``.

Each device receives ``samples_per_device`` IID samples drawn without
replacement from the training pool; a disjoint ``validation_size`` subset of the
pool is the validation split (tuning only). Both depend only on the run seed,
so all methods of one seed see identical data (paired comparisons).

Data live under ``<data_root>/slimqfl_pole_angle/`` (``data_root`` is resolved
by the shared runtime from ``--data-root``, ``DATA_DIR`` or ``<repo>/data``).
"""

from __future__ import annotations

import gzip
import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)

PAPER_DATA_DIRNAME = "slimqfl_pole_angle"
MEDICAL_CLASSES = ("AbdomenCT", "HeadCT")


def paper_data_dir(cfg: dict) -> Path:
    """Return ``<data_root>/slimqfl_pole_angle`` and check that it exists."""
    root = Path(cfg["data_root"]) / PAPER_DATA_DIRNAME
    if not root.is_dir():
        raise FileNotFoundError(
            f"Data directory {root} not found; see the README's Data section for the download commands"
        )
    return root


def _read_idx(path: Path, expected_magic: int) -> np.ndarray:
    with gzip.open(path, "rb") as handle:
        raw = handle.read()
    magic = int.from_bytes(raw[0:4], "big")
    if magic != expected_magic:
        raise ValueError(f"{path}: magic {magic} != {expected_magic}")
    count = int.from_bytes(raw[4:8], "big")
    if expected_magic == 2051:
        rows = int.from_bytes(raw[8:12], "big")
        cols = int.from_bytes(raw[12:16], "big")
        return np.frombuffer(raw, dtype=np.uint8, offset=16).reshape(count, rows, cols)
    return np.frombuffer(raw, dtype=np.uint8, offset=8).reshape(count)


def block_mean_downsample(images: np.ndarray, size: int) -> np.ndarray:
    """Downscale square images by an integer factor with block means.

    For an integer factor this equals OpenCV's ``INTER_AREA`` interpolation,
    which the paper names.
    """
    count, height, width = images.shape
    if height % size or width % size:
        raise ValueError(f"Image size {height}x{width} is not a multiple of {size}")
    factor_h, factor_w = height // size, width // size
    blocks = images.reshape(count, size, factor_h, size, factor_w)
    return blocks.mean(axis=(2, 4))


def load_mini_mnist(cfg: dict, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (features ``(n, 16)`` float64 in [0, 1], labels ``(n,)``) for 'train' or 'test'."""
    raw_dir = paper_data_dir(cfg) / "mnist" / "raw"
    prefix = "train" if split == "train" else "t10k"
    images = _read_idx(raw_dir / f"{prefix}-images-idx3-ubyte.gz", 2051)
    labels = _read_idx(raw_dir / f"{prefix}-labels-idx1-ubyte.gz", 2049)
    classes = list(cfg["dataset"]["classes"])
    keep = np.isin(labels, classes)
    images = images[keep].astype(np.float64) / 255.0
    labels = labels[keep]
    remap = {label: index for index, label in enumerate(classes)}
    labels = np.array([remap[int(label)] for label in labels], dtype=np.int64)
    side = cfg["dataset"]["image_side"]
    features = block_mean_downsample(images, side).reshape(len(images), side * side)
    return features, labels


def _medical_mnist_arrays(cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """All AbdomenCT/HeadCT images as 4x4 features; cached as a derived ``.npz``."""
    from PIL import Image

    base = paper_data_dir(cfg) / "medical_mnist"
    side = cfg["dataset"]["image_side"]
    cache = base / f"derived_abdomenct_headct_{side}x{side}.npz"
    if cache.is_file():
        stored = np.load(cache)
        return stored["features"], stored["labels"]
    features, labels = [], []
    for label, class_name in enumerate(MEDICAL_CLASSES):
        files = sorted((base / "resized" / class_name).glob("*.jpeg"))
        if len(files) != 10000:
            raise FileNotFoundError(
                f"Expected 10000 images in {class_name}, found {len(files)}"
            )
        images = np.stack(
            [
                np.asarray(Image.open(path).convert("L"), dtype=np.float64)
                for path in files
            ]
        )
        features.append(
            block_mean_downsample(images / 255.0, side).reshape(len(files), side * side)
        )
        labels.append(np.full(len(files), label, dtype=np.int64))
    features_all = np.concatenate(features)
    labels_all = np.concatenate(labels)
    np.savez_compressed(cache, features=features_all, labels=labels_all)
    logger.info("ARTIFACT_WRITTEN | path=%s | note=derived Medical MNIST cache", cache)
    return features_all, labels_all


def load_medical_mnist(cfg: dict, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Seeded per-class split: ``train_per_class`` train, ``test_per_class`` test."""
    features, labels = _medical_mnist_arrays(cfg)
    dataset_cfg = cfg["dataset"]
    rng = np.random.default_rng(int(dataset_cfg["split_seed"]))
    chosen = []
    for label in range(len(MEDICAL_CLASSES)):
        indices = rng.permutation(np.flatnonzero(labels == label))
        train_count = dataset_cfg["train_per_class"]
        test_count = dataset_cfg["test_per_class"]
        if split == "train":
            chosen.append(indices[:train_count])
        else:
            chosen.append(indices[train_count : train_count + test_count])
    selected = np.concatenate(chosen)
    return features[selected], labels[selected]


# torchquantum's MNIST example normalises with these MNIST statistics and feeds
# the standardised values to the encoder as rotation angles.
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


def scale_features(features: np.ndarray, dataset_cfg: dict) -> np.ndarray:
    """Apply ``dataset.feature_scaling`` to pixel features in [0, 1].

    The QSNN encoder rotates by ``pi * feature``. ``"unit"`` keeps pixels in
    [0, 1] (rotation angles in [0, pi], primary protocol). ``"mnist_standardise"``
    maps a pixel x to ``(x - 0.1307) / 0.3081 / pi`` so that the rotation angle is
    the standardised pixel value, as in torchquantum's MNIST example (gap
    diagnosis G1). The paper states neither.

    Raises
    ------
    ValueError
        If the scaling is unknown or does not apply to the dataset.
    """
    scaling = dataset_cfg["feature_scaling"]
    if scaling == "unit":
        return features
    if scaling == "mnist_standardise":
        if dataset_cfg["name"] != "mini_mnist":
            raise ValueError(
                "mnist_standardise uses MNIST statistics; dataset is "
                f"{dataset_cfg['name']!r}"
            )
        return (features - MNIST_MEAN) / MNIST_STD / np.pi
    raise ValueError(f"Unknown dataset.feature_scaling {scaling!r}")


def load_pool(cfg: dict, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Load the full train pool or test set of the configured dataset, scaled."""
    name = cfg["dataset"]["name"]
    if split not in ("train", "test"):
        raise ValueError(f"Unknown pool split {split!r}")
    if name == "mini_mnist":
        features, labels = load_mini_mnist(cfg, split)
    elif name == "medical_mnist":
        features, labels = load_medical_mnist(cfg, split)
    else:
        raise ValueError(f"Unknown dataset {name!r}")
    return scale_features(features, cfg["dataset"]), labels


class FederatedData:
    """Device shards, validation and test tensors for one seed.

    Attributes
    ----------
    device_features : torch.Tensor
        ``(N, samples_per_device, F)``.
    device_labels : torch.Tensor
        ``(N, samples_per_device)``.
    validation_features, validation_labels, test_features, test_labels : torch.Tensor
        Evaluation splits.
    num_features, num_classes : int
    """

    def __init__(self, cfg: dict, seed: int, dtype: torch.dtype = torch.float32):
        dataset_cfg = cfg["dataset"]
        num_devices = int(cfg["federated"]["num_devices"])
        per_device = int(dataset_cfg["samples_per_device"])
        validation_size = int(dataset_cfg["validation_size"])
        train_x, train_y = load_pool(cfg, "train")
        test_x, test_y = load_pool(cfg, "test")
        needed = num_devices * per_device + validation_size
        if needed > len(train_x):
            raise ValueError(f"Need {needed} training samples, pool has {len(train_x)}")
        # Sub-stream 101 of the seed: data assignment is independent of init,
        # batch order and fading draws, and identical across methods.
        order = np.random.default_rng([seed, 101]).permutation(len(train_x))
        device_index = order[: num_devices * per_device].reshape(
            num_devices, per_device
        )
        validation_index = order[num_devices * per_device : needed]
        self.device_features = torch.as_tensor(train_x[device_index], dtype=dtype)
        self.device_labels = torch.as_tensor(train_y[device_index])
        self.validation_features = torch.as_tensor(
            train_x[validation_index], dtype=dtype
        )
        self.validation_labels = torch.as_tensor(train_y[validation_index])
        self.test_features = torch.as_tensor(test_x, dtype=dtype)
        self.test_labels = torch.as_tensor(test_y)
        self.num_features = train_x.shape[1]
        self.num_classes = int(train_y.max()) + 1
        self.description = {
            "name": dataset_cfg["name"],
            "train_pool_size": int(len(train_x)),
            "test_size": int(len(test_x)),
            "devices": num_devices,
            "samples_per_device": per_device,
            "validation_size": validation_size,
            "num_features": int(self.num_features),
            "num_classes": int(self.num_classes),
        }


def build_dataloader(cfg: dict, split: str, seed: int | None = None) -> DataLoader:
    """Return a DataLoader over the device data ('train'), validation or test split.

    Parameters
    ----------
    cfg : dict
        Resolved configuration.
    split : str
        'train' (all device samples), 'validation' or 'test'.
    seed : int, optional
        Defaults to ``cfg['seed']``.

    Returns
    -------
    torch.utils.data.DataLoader
        Batches of (features ``(B, F)`` float32, labels ``(B,)`` int64).
    """
    data = FederatedData(cfg, int(cfg["seed"] if seed is None else seed))
    if split == "train":
        features = data.device_features.reshape(-1, data.num_features)
        labels = data.device_labels.reshape(-1)
        batch_size = int(cfg["training"]["batch_size"])
    elif split == "validation":
        features, labels = data.validation_features, data.validation_labels
        batch_size = int(cfg["dataset"]["test_batch_size"])
    elif split == "test":
        features, labels = data.test_features, data.test_labels
        batch_size = int(cfg["dataset"]["test_batch_size"])
    else:
        raise ValueError(f"Unknown split {split!r}")
    return DataLoader(
        TensorDataset(features, labels), batch_size=batch_size, shuffle=False
    )
