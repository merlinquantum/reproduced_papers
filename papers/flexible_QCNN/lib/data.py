"""MNIST loading for the flexible-stride QCNN reproduction.

The paper (Sec. V) downsizes MNIST digits from 28x28 to 4x4 with bilinear
interpolation, keeps two digit classes, and normalises every image by its
Frobenius norm (Sec. III A, Eq. 2). Raw IDX files are read with numpy so the
reproduction does not depend on torchvision.

Splits
------
Images that are all zero after resizing cannot be normalised. They raise an\nerror unless ``dataset.drop_zero_images`` is true, in which case they are\nremoved before splitting.\n\n``train`` and ``val`` come from the MNIST training set (a fixed, seeded hold-out
of ``dataset.val_fraction``). ``test`` is the full MNIST test set restricted to
the digit pair. ``test_subset`` draws ``dataset.test_subset_size`` images from
``test`` with the run seed, matching the paper's "128 samples in the MNIST test
dataset" (which 128 the authors used is not stated).
"""

from __future__ import annotations

import functools
import gzip
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from runtime_lib.data_paths import ENV_DATA_ROOT, resolve_data_root

_REPO_ROOT = Path(__file__).resolve().parents[3]
PAPER_DATA_DIRNAME = "flexible_QCNN"
_IDX_FILES = {
    "train": ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"),
    "test": ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"),
}
SPLITS = ("train", "val", "test", "test_subset")


def mnist_raw_dir(cfg: dict) -> Path:
    """Return the directory holding the four MNIST IDX gzip files.

    Parameters
    ----------
    cfg : dict
        Resolved configuration. ``data_root`` (set by ``--data-root`` or the
        ``DATA_DIR`` environment variable through the shared runtime) selects
        the shared data root.

    Returns
    -------
    pathlib.Path
        ``<data_root>/flexible_QCNN/mnist/MNIST/raw``.
    """
    preferred = (
        cfg.get("data_root") or os.environ.get(ENV_DATA_ROOT) or _REPO_ROOT / "data"
    )
    # Pass the repository root explicitly: runtime_lib's cwd-based detection
    # stops at this paper's own implementation.py when run from the paper folder.
    root = resolve_data_root(preferred, _REPO_ROOT)
    return root / PAPER_DATA_DIRNAME / "mnist" / "MNIST" / "raw"


@functools.lru_cache(maxsize=4)
def read_idx(path: Path) -> np.ndarray:
    """Read one gzip-compressed IDX file into a numpy array.

    Parameters
    ----------
    path : pathlib.Path
        IDX file (``*-idx3-ubyte.gz`` images or ``*-idx1-ubyte.gz`` labels).

    Returns
    -------
    numpy.ndarray
        ``uint8`` array with the shape stored in the IDX header.

    Raises
    ------
    FileNotFoundError
        If the file is missing.
    ValueError
        If the magic number is not an unsigned-byte IDX header.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"MNIST file not found: {path}. Run the find-and-download-data "
            "re-acquisition command recorded in papers/flexible_QCNN/LOG.md."
        )
    with gzip.open(path, "rb") as handle:
        raw = handle.read()
    magic = int.from_bytes(raw[0:4], "big")
    if magic >> 8 != 0x08:
        raise ValueError(f"{path} is not an unsigned-byte IDX file (magic {magic:#x})")
    ndim = magic & 0xFF
    shape = tuple(
        int.from_bytes(raw[4 + 4 * i : 8 + 4 * i], "big") for i in range(ndim)
    )
    data = np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim)
    return data.reshape(shape)


def downscale(
    images: np.ndarray, image_size: int, antialias: bool, dtype: torch.dtype
) -> torch.Tensor:
    """Bilinearly resize 28x28 digits to ``image_size`` x ``image_size``.

    Parameters
    ----------
    images : numpy.ndarray
        ``uint8`` array of shape ``(n, 28, 28)`` with pixel values in [0, 255].
    image_size : int
        Output side length M (the paper uses 4).
    antialias : bool
        Passed to ``torch.nn.functional.interpolate``. ``True`` gives the
        area-weighted bilinear filter of PIL/torchvision resizing. ``False``
        is point-sampled bilinear: at a 28 -> 4 reduction it samples source
        coordinates 3, 10, 17, 24 exactly, keeps about 3 non-zero pixels per
        digit, and makes 0.2-1.8 % of digit-pair images entirely zero.
    dtype : torch.dtype
        Output dtype.

    Returns
    -------
    torch.Tensor
        Shape ``(n, 1, M, M)``, not normalised.
    """
    pixels = torch.as_tensor(images, dtype=dtype).unsqueeze(1)
    return F.interpolate(
        pixels,
        size=(image_size, image_size),
        mode="bilinear",
        align_corners=False,
        antialias=antialias,
    )


def frobenius_normalize(images: torch.Tensor) -> torch.Tensor:
    """Divide each image by its Frobenius norm (Eq. 2)."""
    norms = images.flatten(1).norm(dim=1)
    if torch.any(norms <= 0):
        raise ValueError(
            "An image is all zero after resizing; it cannot be normalised."
        )
    return images / norms.view(-1, 1, 1, 1)


def _pair_selection(
    labels: np.ndarray, classes: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Return indices of the two digit classes and their 0/1 targets."""
    if len(classes) != 2 or classes[0] == classes[1]:
        raise ValueError(
            f"dataset.classes must name two distinct digits, got {classes}"
        )
    mask = np.isin(labels, classes)
    indices = np.flatnonzero(mask)
    targets = (labels[indices] == classes[1]).astype(np.int64)
    return indices, targets


def load_split(
    cfg: dict, split: str, seed: int, normalize: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load one split of the 4x4 digit-pair task as tensors.

    Parameters
    ----------
    cfg : dict
        Resolved configuration with a ``dataset`` section holding ``classes``,
        ``image_size``, ``antialias``, ``drop_zero_images``, ``val_fraction``, ``split_seed`` and
        ``test_subset_size``.
    split : str
        One of ``train``, ``val``, ``test`` or ``test_subset``.
    seed : int
        Seed for ``test_subset`` sampling. Ignored for the other splits.
    normalize : bool
        If True, divide each image by its Frobenius norm (Eq. 2). If False,
        return pixels on the [0, 1] scale (resized values divided by 255), so
        that pixel noise can be added before normalisation (Phase 4 noise
        study). Default value is True.

    Returns
    -------
    tuple of torch.Tensor
        Images ``(n, 1, M, M)``, unit Frobenius norm or [0, 1] pixels per
        ``normalize``, and integer targets ``(n,)`` where 1 means
        ``classes[1]``.

    Raises
    ------
    ValueError
        If ``split`` is unknown or the subset is larger than the test pair.
    """
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS}")
    dataset_cfg = cfg["dataset"]
    dtype = cfg["dtype"].torch
    source = "train" if split in ("train", "val") else "test"
    image_file, label_file = _IDX_FILES[source]
    raw_dir = mnist_raw_dir(cfg)
    images = read_idx(raw_dir / image_file)
    labels = read_idx(raw_dir / label_file)
    indices, targets = _pair_selection(labels, list(dataset_cfg["classes"]))

    resized = downscale(
        images[indices], dataset_cfg["image_size"], dataset_cfg["antialias"], dtype
    )
    nonzero = resized.flatten(1).norm(dim=1) > 0
    n_zero = int((~nonzero).sum())
    if n_zero:
        if not dataset_cfg["drop_zero_images"]:
            raise ValueError(
                f"{n_zero} {source} images of classes {dataset_cfg['classes']} are all zero "
                "after resizing and cannot be Frobenius-normalised. Set "
                "dataset.antialias=true, or dataset.drop_zero_images=true to drop them."
            )
        resized, targets = resized[nonzero], targets[nonzero.numpy()]
        indices = indices[nonzero.numpy()]

    if split in ("train", "val"):
        # The train/validation split is fixed by split_seed so that every run
        # seed trains on the same data; seeds then vary initialisation and the
        # test subset only.
        order = np.random.default_rng(dataset_cfg["split_seed"]).permutation(
            len(indices)
        )
        n_val = int(round(dataset_cfg["val_fraction"] * len(indices)))
        chosen = order[:n_val] if split == "val" else order[n_val:]
    elif split == "test":
        chosen = np.arange(len(indices))
    else:
        size = dataset_cfg["test_subset_size"]
        if size > len(indices):
            raise ValueError(
                f"test_subset_size {size} exceeds the {len(indices)} test images"
            )
        chosen = np.sort(
            np.random.default_rng(seed).choice(len(indices), size, replace=False)
        )

    selected = resized[chosen]
    x = frobenius_normalize(selected) if normalize else selected / 255.0
    y = torch.as_tensor(targets[chosen])
    return x, y


def build_dataloader(cfg: dict, split: str, seed: int | None = None) -> DataLoader:
    """Build a DataLoader for one split.

    Parameters
    ----------
    cfg : dict
        Resolved configuration; ``training.batch_size`` sets the batch size.
    split : str
        One of ``train``, ``val``, ``test`` or ``test_subset``.
    seed : int | None
        Seed for ``test_subset`` sampling and training-batch shuffling. If
        omitted, ``cfg["seed"]`` is used. Default value is None.

    Returns
    -------
    torch.utils.data.DataLoader
        Batches of ``(images, targets)``; shuffled only for ``train``.
    """
    run_seed = cfg["seed"] if seed is None else seed
    x, y = load_split(cfg, split, run_seed)
    generator = torch.Generator().manual_seed(run_seed)
    return DataLoader(
        TensorDataset(x, y),
        batch_size=cfg["training"]["batch_size"],
        shuffle=split == "train",
        generator=generator,
    )
