"""MNIST inputs amplitude-encoded on ``num_qubits`` qubits.

Grant et al. (2019) use MNIST twice: as "amplitude-encoded, downsampled,
normalized" inputs for Fig. 1(b) and as 700 images resized to 32x32 (1024
amplitudes, 10 qubits) for the even/odd classifier of Fig. 2. The paper does not
give the image subset or the resizing method; the choices made here (seeded
random subset, bilinear resize) are listed in the README.

The dataset lives under the shared data root, ``<data_root>/BP_identity_init/
mnist``, where ``data_root`` comes from ``--data-root``, the ``DATA_DIR``
environment variable or ``<repo>/data`` (resolved by the shared runtime).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, TensorDataset

PAPER_DATA_DIRNAME = "BP_identity_init"
MNIST_IMAGE_SIDE = 28
_PAPER_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _PAPER_DIR.parents[1]
_MISRESOLVED_DEFAULT_ROOT = _PAPER_DIR / "data"


def mnist_root(data_root: str | Path) -> Path:
    """Return the torchvision root that holds ``MNIST/raw``.

    Parameters
    ----------
    data_root : str | pathlib.Path
        Shared data root resolved by the runtime.

    Returns
    -------
    pathlib.Path
        ``<data_root>/BP_identity_init/mnist``.
    """
    root = Path(data_root)
    # TODO: remove this shim once runtime_lib.data_paths.find_repo_root stops
    # treating a paper folder as the repository root. The shared runtime changes
    # the working directory to the paper folder before resolving its default
    # data root; the paper folder has its own implementation.py, so the default
    # becomes papers/BP_identity_init/data instead of <repo>/data. Only that
    # exact, non-existent default is mapped back; an explicit --data-root or
    # DATA_DIR that exists is used as given.
    if root.resolve() == _MISRESOLVED_DEFAULT_ROOT and not root.exists():
        root = _REPO_ROOT / "data"
    return root / PAPER_DATA_DIRNAME / "mnist"


def amplitude_grid_shape(num_qubits: int) -> tuple[int, int]:
    """Return the image grid whose pixel count is ``2**num_qubits``.

    Parameters
    ----------
    num_qubits : int
        Number of qubits that hold the image.

    Returns
    -------
    tuple[int, int]
        ``(height, width) = (2**ceil(n/2), 2**floor(n/2))``; 32x32 for 10 qubits.
    """
    return 2 ** math.ceil(num_qubits / 2), 2 ** (num_qubits // 2)


def encode_images_as_amplitudes(
    images: torch.Tensor, num_qubits: int, real_dtype: torch.dtype
) -> torch.Tensor:
    """Resize images to ``2**num_qubits`` pixels and normalize them to unit length.

    Parameters
    ----------
    images : torch.Tensor
        Tensor ``(count, 28, 28)`` of pixel intensities.
    num_qubits : int
        Number of qubits that hold each image.
    real_dtype : torch.dtype
        Real dtype of the returned amplitudes.

    Returns
    -------
    torch.Tensor
        Real tensor ``(count, 2**num_qubits)`` with unit-norm rows. Row-major
        flattening: pixel ``(row, column)`` is basis state ``row * width +
        column``.

    Raises
    ------
    ValueError
        If a resized image is entirely zero and cannot be normalized.
    """
    height, width = amplitude_grid_shape(num_qubits)
    is_downsampling = height < MNIST_IMAGE_SIDE or width < MNIST_IMAGE_SIDE
    resized = torch.nn.functional.interpolate(
        images.to(torch.float64)[:, None],
        size=(height, width),
        mode="bilinear",
        align_corners=False,
        antialias=is_downsampling,
    )
    flattened = resized.reshape(images.shape[0], height * width)
    norms = flattened.norm(dim=1, keepdim=True)
    if bool((norms == 0).any()):
        raise ValueError(
            f"{int((norms == 0).sum())} image(s) are all-zero after resizing to "
            f"{height}x{width} and cannot be amplitude encoded."
        )
    return (flattened / norms).to(real_dtype)


def load_amplitude_dataset(
    data_cfg: dict[str, Any],
    data_root: str | Path,
    split: str,
    num_qubits: int,
    real_dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    """Load a seeded random MNIST subset as amplitude vectors with parity labels.

    Parameters
    ----------
    data_cfg : dict
        Needs ``dataset`` (must be ``"mnist"``), ``num_images`` and
        ``subset_seed``.
    data_root : str | pathlib.Path
        Shared data root.
    split : str
        ``"train"`` (MNIST training split) or ``"test"`` (MNIST test split).
    num_qubits : int
        Number of qubits that hold each image.
    real_dtype : torch.dtype
        Real dtype of the amplitudes.

    Returns
    -------
    dict[str, torch.Tensor]
        ``amplitudes`` ``(num_images, 2**num_qubits)``, ``is_even``
        ``(num_images,)`` (1 for even digits, 0 for odd, as in the paper),
        ``digits`` ``(num_images,)`` and ``source_indices`` ``(num_images,)``
        (positions in the MNIST split).

    Raises
    ------
    ValueError
        If the dataset name or split is unsupported, or the subset is larger
        than the split.
    FileNotFoundError
        If MNIST is not present under the data root.
    """
    from torchvision.datasets import MNIST

    if data_cfg["dataset"] != "mnist":
        raise ValueError(f"Unsupported dataset '{data_cfg['dataset']}'.")
    if split not in ("train", "test"):
        raise ValueError(f"Unknown split '{split}'; use 'train' or 'test'.")

    root = mnist_root(data_root)
    try:
        dataset = MNIST(str(root), train=(split == "train"), download=False)
    except RuntimeError as error:
        raise FileNotFoundError(
            f"MNIST was not found under {root}. Download it once with: python -c "
            '"from torchvision.datasets import MNIST; '
            f"MNIST(r'{root}', train=True, download=True); "
            f"MNIST(r'{root}', train=False, download=True)\""
        ) from error

    num_images = int(data_cfg["num_images"])
    if num_images > len(dataset):
        raise ValueError(
            f"Requested {num_images} images but the {split} split has {len(dataset)}."
        )
    subset_generator = torch.Generator().manual_seed(int(data_cfg["subset_seed"]))
    source_indices = torch.randperm(len(dataset), generator=subset_generator)[
        :num_images
    ]
    digits = dataset.targets[source_indices]
    amplitudes = encode_images_as_amplitudes(
        dataset.data[source_indices], num_qubits, real_dtype
    )
    return {
        "amplitudes": amplitudes,
        "is_even": (digits % 2 == 0).to(real_dtype),
        "digits": digits,
        "source_indices": source_indices,
    }


def build_dataloader(
    cfg: dict[str, Any], split: str, num_qubits: int | None = None
) -> DataLoader:
    """Build a loader of ``(amplitudes, is_even)`` batches.

    Parameters
    ----------
    cfg : dict
        Resolved configuration with ``data`` (see
        :func:`load_amplitude_dataset`, plus ``batch_size``), ``data_root``,
        ``dtype`` and ``circuit.num_qubits``.
    split : str
        ``"train"`` or ``"test"``.
    num_qubits : int | None
        Number of qubits that hold each image. If omitted,
        ``cfg["circuit"]["num_qubits"]`` is used and must be an integer. Default
        value is None.

    Returns
    -------
    torch.utils.data.DataLoader
        Loader over the seeded subset; the training split is shuffled with a
        generator seeded by ``data.subset_seed``.

    Raises
    ------
    TypeError
        If ``num_qubits`` is omitted and the configuration lists several sizes.
    """
    from runtime_lib.dtypes import dtype_torch

    if num_qubits is None:
        num_qubits = cfg["circuit"]["num_qubits"]
        if not isinstance(num_qubits, int):
            raise TypeError(
                "circuit.num_qubits is not a single integer; pass num_qubits."
            )
    data_cfg = cfg["data"]
    dataset = load_amplitude_dataset(
        data_cfg, cfg["data_root"], split, num_qubits, dtype_torch(cfg["dtype"])
    )
    shuffle_generator = torch.Generator().manual_seed(int(data_cfg["subset_seed"]))
    return DataLoader(
        TensorDataset(dataset["amplitudes"], dataset["is_even"]),
        batch_size=int(data_cfg["batch_size"]),
        shuffle=(split == "train"),
        generator=shuffle_generator,
    )
