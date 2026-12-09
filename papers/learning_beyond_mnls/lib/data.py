"""Synthetic data for the reproduction: the paper's own distributions (README, Data).

The paper has no dataset. Every experiment uses the distributions its theorems
state, so this module generates data on the fly and never writes it to disk.

* S1: Fourier regression data. x ~ U[0, 2 pi)^d, integer spectrum Omega with one
  representative per +-pair, feature map phi(x) = p^-1/2 [cos(Omega x), sin(Omega x)]
  (paper Eq. 15 / F1), and a random target f* = beta*^T phi with sup |f*| <= 1.
* S5: Thm. 6 random-coefficient functions on the same feature map.

Feature column order: ``[constant (optional), cos_1 .. cos_p, sin_1 .. sin_p]``.
The optional constant column is 1 / sqrt(p), the convention under which Prop. 1
reads ||beta||^2 = p (2 E[f^2] - E[f]^2).

The quantum signal models S2-S4 live in ``lib/quantum.py``.
"""

from __future__ import annotations

import itertools
import logging
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .seeding import stream

logger = logging.getLogger(__name__)

TWO_PI = 2.0 * np.pi


def integer_spectrum(d: int, p: int | None = None, L: int | None = None) -> np.ndarray:
    """Return integer frequencies, one representative per +-pair, zero excluded.

    Parameters
    ----------
    d : int
        Input dimension.
    p : int | None
        For ``d = 1``: the spectrum is ``{1, ..., p}``. Default value is None.
    L : int | None
        For ``d >= 1``: the spectrum is the half-space of ``[-L, L]^d \\ {0}``
        (first nonzero coordinate positive). Default value is None.

    Returns
    -------
    numpy.ndarray
        Integer array of shape ``(p, d)``.

    Raises
    ------
    ValueError
        If neither or both of ``p`` and ``L`` are given, or ``p`` is given with
        ``d > 1``.
    """
    if (p is None) == (L is None):
        raise ValueError("Give exactly one of p (d = 1 only) or L")
    if p is not None:
        if d != 1:
            raise ValueError("p defines the spectrum only for d = 1; use L for d > 1")
        return np.arange(1, p + 1, dtype=np.int64)[:, None]
    grid = np.array(list(itertools.product(range(-L, L + 1), repeat=d)), dtype=np.int64)
    first_nonzero = np.argmax(grid != 0, axis=1)
    leading = grid[np.arange(len(grid)), first_nonzero]
    keep = leading > 0
    return grid[keep]


def sample_inputs(rng: np.random.Generator, M: int, d: int) -> np.ndarray:
    """Draw M inputs uniformly from [0, 2 pi)^d, shape ``(M, d)``, float64."""
    return rng.uniform(0.0, TWO_PI, size=(M, d))


def fourier_features(
    X: np.ndarray, omegas: np.ndarray, include_constant: bool = False
) -> np.ndarray:
    """Evaluate the Fourier feature map (paper Eq. 15 / F1).

    Parameters
    ----------
    X : numpy.ndarray
        Inputs, shape ``(M, d)``.
    omegas : numpy.ndarray
        Frequencies, shape ``(p, d)``.
    include_constant : bool
        Prepend the constant feature 1 / sqrt(p). Default value is False.

    Returns
    -------
    numpy.ndarray
        Feature matrix, shape ``(M, 2p)`` or ``(M, 2p + 1)``.
    """
    p = omegas.shape[0]
    angles = X @ omegas.T.astype(np.float64)
    blocks = [np.cos(angles), np.sin(angles)]
    if include_constant:
        blocks.insert(0, np.ones((X.shape[0], 1)))
    return np.concatenate(blocks, axis=1) / np.sqrt(p)


def feature_dimension(p: int, include_constant: bool) -> int:
    """Number of feature columns for p frequencies."""
    return 2 * p + int(include_constant)


def random_target_coefficients(
    rng: np.random.Generator, n_features: int, variant: str, sparsity: int | None = None
) -> np.ndarray:
    """Draw a target weight vector beta* with sup |beta*^T phi| <= 1.

    Entries are U[-1, 1] (dense) or s nonzero U[-1, 1] entries at uniform
    positions (sparse). The vector is rescaled by sqrt(p) / ||beta*||_1 with
    p = n_features // 2. Every feature satisfies |phi_j| <= 1 / sqrt(p), so
    |f*(x)| <= ||beta*||_1 / sqrt(p) = 1 for all x.

    Parameters
    ----------
    rng : numpy.random.Generator
        Data stream.
    n_features : int
        Length of beta* (2p, or 2p + 1 with the constant feature).
    variant : str
        ``"dense"`` or ``"sparse"``.
    sparsity : int | None
        Number of nonzero entries for ``"sparse"``. Default value is None.

    Returns
    -------
    numpy.ndarray
        beta*, shape ``(n_features,)``.
    """
    if variant == "dense":
        beta = rng.uniform(-1.0, 1.0, size=n_features)
    elif variant == "sparse":
        if sparsity is None or not 1 <= sparsity <= n_features:
            raise ValueError(
                f"sparse target needs 1 <= sparsity <= {n_features}, got {sparsity}"
            )
        beta = np.zeros(n_features)
        positions = rng.choice(n_features, size=sparsity, replace=False)
        beta[positions] = rng.uniform(-1.0, 1.0, size=sparsity)
    else:
        raise ValueError(f"Unknown target variant: {variant!r}")
    p = n_features // 2
    return beta * (np.sqrt(p) / np.abs(beta).sum())


def generate_fourier_dataset(data_cfg: dict, seed: int, keys: tuple) -> dict:
    """Generate one S1 dataset: train and test inputs, features and labels.

    Parameters
    ----------
    data_cfg : dict
        Required keys: ``d``, ``M``, ``n_test``, ``target`` (``"dense"`` or
        ``"sparse"``), ``include_constant``, and either ``p`` (d = 1) or ``L``.
        ``sparsity`` is required for sparse targets. An explicit frequency set
        ``omegas`` (shape ``(p, d)``) overrides ``p``/``L``; the photonic models
        of Phase 4 have non-contiguous spectra.
    seed : int
        Top-level seed.
    keys : tuple
        Stream path after ``"data"``, e.g. ``("e1", M, p, repetition)``.

    Returns
    -------
    dict
        ``omegas``, ``X_train``, ``Phi_train``, ``y_train``, ``X_test``,
        ``Phi_test`` (None when ``n_test`` is 0), ``y_test``, ``beta_star``.
    """
    d = data_cfg["d"]
    if data_cfg.get("omegas") is not None:
        omegas = np.asarray(data_cfg["omegas"], dtype=np.int64)
        if omegas.ndim != 2 or omegas.shape[1] != d:
            raise ValueError(f"omegas must have shape (p, {d}), got {omegas.shape}")
    else:
        omegas = integer_spectrum(d, p=data_cfg.get("p"), L=data_cfg.get("L"))
    include_constant = data_cfg["include_constant"]
    n_features = feature_dimension(omegas.shape[0], include_constant)

    target_rng = stream(seed, "data", *keys, "target")
    beta_star = random_target_coefficients(
        target_rng, n_features, data_cfg["target"], data_cfg.get("sparsity")
    )
    X_train = sample_inputs(stream(seed, "data", *keys, "train_x"), data_cfg["M"], d)
    Phi_train = fourier_features(X_train, omegas, include_constant)
    X_test = sample_inputs(stream(seed, "data", *keys, "test_x"), data_cfg["n_test"], d)
    Phi_test = (
        fourier_features(X_test, omegas, include_constant)
        if data_cfg["n_test"] > 0
        else None
    )
    return {
        "omegas": omegas,
        "include_constant": include_constant,
        "X_train": X_train,
        "Phi_train": Phi_train,
        "y_train": Phi_train @ beta_star,
        "X_test": X_test,
        "Phi_test": Phi_test,
        "y_test": Phi_test @ beta_star if Phi_test is not None else np.zeros(0),
        "beta_star": beta_star,
    }


def describe_labels(y: np.ndarray) -> dict:
    """Empirical mean, variance and max |y| of a label vector (spec: report per set)."""
    return {
        "n": int(y.size),
        "mean": float(np.mean(y)) if y.size else float("nan"),
        "var": float(np.var(y)) if y.size else float("nan"),
        "max_abs": float(np.max(np.abs(y))) if y.size else float("nan"),
    }


def thm6_sigma(d: int, L: int, c: float) -> float:
    """sigma = c / (d (log d + log L)) from Thm. 6 (constant c is unstated in the paper)."""
    if L < 2:
        raise ValueError("Thm. 6 sigma needs L >= 2 (log L > 0)")
    return c / (d * (np.log(d) + np.log(L)))


def thm6_coefficients(rng: np.random.Generator, p: int, sigma: float) -> np.ndarray:
    """Draw Thm. 6 coefficients beta_{omega,cos}, beta_{omega,sin} iid U[-sigma, sigma]."""
    return rng.uniform(-sigma, sigma, size=2 * p)


def resolve_data_root(cfg: dict) -> str | None:
    """Return the data root from ``DATA_DIR`` or ``cfg["data_root"]``.

    The experiments only generate synthetic data, so the root is recorded for
    provenance and is not read.
    """
    return os.environ.get("DATA_DIR") or cfg.get("data_root")


def build_dataloader(cfg: dict, split: str) -> DataLoader:
    """Build a loader over one S1 dataset split.

    Parameters
    ----------
    cfg : dict
        Resolved configuration with a ``data`` section (see
        :func:`generate_fourier_dataset`) plus ``data.batch_size`` and
        ``data.repetition``.
    split : str
        ``"train"`` or ``"test"``.

    Returns
    -------
    torch.utils.data.DataLoader
        Batches ``(X, Phi, y)`` as float64 tensors; X has shape ``(batch, d)``.
    """
    data_cfg = cfg["data"]
    dataset = generate_fourier_dataset(
        data_cfg, cfg["seed"], ("loader", data_cfg["M"], data_cfg["repetition"])
    )
    if split == "train":
        arrays = (dataset["X_train"], dataset["Phi_train"], dataset["y_train"])
    elif split == "test":
        if dataset["Phi_test"] is None:
            raise ValueError("data.n_test is 0, so there is no test split")
        arrays = (dataset["X_test"], dataset["Phi_test"], dataset["y_test"])
    else:
        raise ValueError(f"Unknown split: {split!r}")
    tensors = [torch.as_tensor(array, dtype=torch.float64) for array in arrays]
    return DataLoader(
        TensorDataset(*tensors), batch_size=data_cfg["batch_size"], shuffle=False
    )
