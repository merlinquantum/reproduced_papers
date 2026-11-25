"""Target distributions and datasets for the QCBM reproduction.

Both targets of Liu and Wang (arXiv:1804.04168) are synthetic and are generated
from the paper's definitions, so nothing is read from the shared data root.

Basis convention (matters for Chow-Liu edges and CNOT wiring): a computational
basis state is an integer ``x`` in ``0 .. 2**n - 1`` and qubit/bit 0 is the most
significant bit, i.e. ``bits[x, 0] = (x >> (n - 1)) & 1``. This matches the
reference implementation (``qcbm/utils.py::unpacknbits``) and the paper's
"0 is the big end" labelling of Fig. 2b.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

BARS_AND_STRIPES = "bars_and_stripes"
GAUSSIAN_MIXTURE = "gaussian_mixture"


def basis_bits(num_qubits: int) -> np.ndarray:
    """Return all bit strings, shape ``(2**n, n)``, most significant bit first."""
    indices = np.arange(2**num_qubits)
    shifts = np.arange(num_qubits - 1, -1, -1)
    return ((indices[:, None] >> shifts) & 1).astype(np.int8)


def bars_and_stripes_valid_mask(rows: int, cols: int) -> np.ndarray:
    """Boolean mask over the ``2**(rows*cols)`` basis states that are bars or stripes.

    A pattern is valid when every row is constant (horizontal bars) or every
    column is constant (vertical stripes). For 3x3 this gives 2^3 + 2^3 - 2 = 14
    patterns (all-zeros and all-ones belong to both families).
    """
    grids = basis_bits(rows * cols).reshape(-1, rows, cols)
    rows_constant = (grids == grids[:, :, :1]).all(axis=(1, 2))
    columns_constant = (grids == grids[:, :1, :]).all(axis=(1, 2))
    return rows_constant | columns_constant


def bars_and_stripes_distribution(rows: int, cols: int) -> np.ndarray:
    """Uniform distribution over the valid Bars-and-Stripes patterns (paper Sec. III A)."""
    valid = bars_and_stripes_valid_mask(rows, cols).astype(np.float64)
    return valid / valid.sum()


def gaussian_mixture_distribution(num_qubits: int) -> np.ndarray:
    """Two-peak Gaussian mixture of paper Eq. (3) over the integers ``0 .. 2**n - 1``.

    ``pi(x) ~ exp(-((x - mu1) / nu)^2 / 2) + exp(-((x - mu2) / nu)^2 / 2)`` with
    ``x_max = 2**n``, ``nu = x_max / 8``, ``mu1 = 2/7 x_max`` and ``mu2 = 5/7 x_max``.
    The paper writes ``x = 1 .. x_max``; we use ``0 .. x_max - 1`` so that the
    integer equals the basis-state index (recorded in LOG.md, negligible effect).
    """
    x_max = 2**num_qubits
    x = np.arange(x_max, dtype=np.float64)
    nu = x_max / 8.0
    first_peak = np.exp(-0.5 * ((x - 2.0 / 7.0 * x_max) / nu) ** 2)
    second_peak = np.exp(-0.5 * ((x - 5.0 / 7.0 * x_max) / nu) ** 2)
    weights = first_peak + second_peak
    return weights / weights.sum()


def empirical_distribution(indices: np.ndarray, num_states: int) -> np.ndarray:
    """Normalized histogram of basis-state indices."""
    counts = np.bincount(indices, minlength=num_states).astype(np.float64)
    return counts / counts.sum()


@dataclass
class Target:
    """A target distribution together with the data the model is trained on.

    Attributes
    ----------
    name : str
        Dataset name (``bars_and_stripes`` or ``gaussian_mixture``).
    num_qubits : int
        Number of qubits ``n``; the distribution has ``2**n`` entries.
    distribution : numpy.ndarray
        Exact target distribution ``pi(x)``.
    training_distribution : numpy.ndarray
        Distribution that enters the MMD loss. For Bars-and-Stripes this is the
        exact distribution (the paper averages over the whole dataset, footnote
        59); for the Gaussian mixture it is the histogram of the training samples.
    kernel_metric : str
        ``hamming`` (squared bit distance) or ``integer`` (squared integer distance).
    valid_mask : numpy.ndarray or None
        Bars-and-Stripes validity mask used for the valid rate chi.
    splits : dict
        Basis-state indices per split (``train``, ``validation``, ``test``).
    """

    name: str
    num_qubits: int
    distribution: np.ndarray
    training_distribution: np.ndarray
    kernel_metric: str
    valid_mask: np.ndarray | None
    splits: dict[str, np.ndarray]

    @property
    def num_states(self) -> int:
        return 2**self.num_qubits


def build_target(dataset_cfg: dict) -> Target:
    """Generate the target distribution and its splits from ``cfg["dataset"]``.

    Parameters
    ----------
    dataset_cfg : dict
        Resolved ``dataset`` section. Required keys: ``name``; for Bars-and-Stripes
        ``rows`` and ``cols``; for the Gaussian mixture ``num_qubits``, ``data_seed``,
        ``num_train_samples``, ``num_validation_samples`` and ``num_test_samples``.

    Returns
    -------
    Target
        The target and its splits.

    Raises
    ------
    ValueError
        If the dataset name is unknown.
    """
    name = dataset_cfg["name"]
    if name == BARS_AND_STRIPES:
        rows, cols = dataset_cfg["rows"], dataset_cfg["cols"]
        distribution = bars_and_stripes_distribution(rows, cols)
        valid_mask = bars_and_stripes_valid_mask(rows, cols)
        valid_indices = np.flatnonzero(valid_mask)
        # The full dataset is the training set; no held-out split exists (limitation
        # recorded in LOG.md), so validation and test reuse the same patterns.
        splits = {
            "train": valid_indices,
            "validation": valid_indices,
            "test": valid_indices,
        }
        return Target(
            name, rows * cols, distribution, distribution, "hamming", valid_mask, splits
        )
    if name == GAUSSIAN_MIXTURE:
        num_qubits = dataset_cfg["num_qubits"]
        distribution = gaussian_mixture_distribution(num_qubits)
        data_rng = np.random.default_rng(dataset_cfg["data_seed"])
        splits = {
            split: data_rng.choice(
                2**num_qubits,
                size=dataset_cfg[f"num_{split_key}_samples"],
                p=distribution,
            )
            for split, split_key in (
                ("train", "train"),
                ("validation", "validation"),
                ("test", "test"),
            )
        }
        training_distribution = empirical_distribution(splits["train"], 2**num_qubits)
        return Target(
            name,
            num_qubits,
            distribution,
            training_distribution,
            "integer",
            None,
            splits,
        )
    raise ValueError(
        f"Unknown dataset name {name!r}; expected {BARS_AND_STRIPES!r} or {GAUSSIAN_MIXTURE!r}"
    )


def build_dataloader(cfg: dict, split: str, target: Target | None = None) -> DataLoader:
    """Return a loader of ``(bit_string, basis_index)`` batches for one split.

    Parameters
    ----------
    cfg : dict
        Resolved configuration; uses ``dataset`` (including ``batch_size``) and ``seed``.
    split : str
        ``train``, ``validation`` or ``test``.
    target : Target or None
        Pre-built target. Default value is None, in which case it is generated.

    Returns
    -------
    torch.utils.data.DataLoader
        Yields ``(bits, indices)`` with ``bits`` of shape ``(batch, num_qubits)``.

    Raises
    ------
    KeyError
        If ``split`` is not one of the available splits.
    """
    if target is None:
        target = build_target(cfg["dataset"])
    indices = torch.as_tensor(target.splits[split], dtype=torch.long)
    bits = torch.as_tensor(
        basis_bits(target.num_qubits)[target.splits[split]], dtype=torch.float64
    )
    generator = torch.Generator().manual_seed(cfg["seed"])
    return DataLoader(
        TensorDataset(bits, indices),
        batch_size=cfg["dataset"]["batch_size"],
        shuffle=(split == "train"),
        generator=generator,
    )
