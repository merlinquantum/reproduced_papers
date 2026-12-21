"""Synthetic quantum-state datasets for the re-uploading experiments.

The paper's inputs are quantum states drawn from simple ensembles, so no files
are read: every split is generated on the fly from ``dataset`` settings and the
run seed (arXiv:2509.18530, Sec. 5). The shared data root is therefore unused.

Every split is drawn from its own CPU ``torch.Generator`` seeded from the run
seed, so splits are independent of each other and of model initialization, and
identical across devices.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, TensorDataset

from .quantum import (
    complex_dtype_for,
    density_from_bloch,
    density_from_statevectors,
    purity,
    reduced_state_first_qubit,
)

CLASSIFICATION_TASKS = (
    "purity",
    "entanglement_entropy",
    "bloch_abs_z",
    "bloch_upper_middle_lower",
)
# "polynomial" fits Sec. 5.1 targets; "purity_regression" fits the continuous
# purity tr(rho^2) of Bloch-ball states, the representability probe for
# Observation 1 (Sec. 5.2).
REGRESSION_TASKS = ("polynomial", "purity_regression")
SPLITS = ("train", "validation", "test")

# Sec. 5.2: this purity threshold makes the two classes exactly balanced for
# Bloch vectors drawn uniformly from the unit ball.
PURITY_THRESHOLD = (1.0 + 2.0 ** (-2.0 / 3.0)) / 2.0

_SPLIT_SEED_OFFSET = {"train": 0, "validation": 1, "test": 2}
_SEED_STRIDE = 1000

# Sec. 5.1 polynomial targets in lambda, as coefficients in descending degree.
POLYNOMIAL_TARGETS = {
    "lambda": {"layers": 1, "coefficients": (1.0, 0.0)},
    "quartic": {"layers": 4, "coefficients": (3.0, -0.6, -1.65, 0.6, 0.3)},
    "cos": {"layers": 2, "coefficients": None},
}


@dataclass
class StateDataset:
    """Inputs, labels, and the metric the labels were derived from.

    Attributes
    ----------
    inputs : torch.Tensor
        Density matrices ``(N, d, d)``, or ``lambda`` values ``(N,)`` for the
        polynomial task.
    labels : torch.Tensor
        Binary labels (classification) or regression targets, shape ``(N,)``.
    metric : torch.Tensor
        Quantity the label was computed from (purity, entropy, ``r_z``, or the
        target value), shape ``(N,)``.
    """

    inputs: torch.Tensor
    labels: torch.Tensor
    metric: torch.Tensor


def real_dtype_from_config(cfg: dict) -> torch.dtype:
    """Return the real dtype selected by the top-level ``dtype`` entry.

    Parameters
    ----------
    cfg : dict
        Resolved configuration. ``cfg["dtype"]`` is a runtime ``DtypeSpec`` or a
        ``torch.dtype``.

    Returns
    -------
    torch.dtype
        ``torch.float32`` or ``torch.float64``.

    Raises
    ------
    ValueError
        If the dtype is missing or not ``float32``/``float64``.
    """
    from runtime_lib.dtypes import dtype_torch

    resolved = dtype_torch(cfg.get("dtype"))
    if resolved not in (torch.float32, torch.float64):
        raise ValueError(
            "Config key 'dtype' must be float32 or float64 for quantum "
            f"simulation, got {cfg.get('dtype')!r}."
        )
    return resolved


def _split_generator(seed: int, split: str) -> torch.Generator:
    if split not in _SPLIT_SEED_OFFSET:
        raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS}.")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed * _SEED_STRIDE + _SPLIT_SEED_OFFSET[split])
    return generator


def _unit_directions(
    count: int, generator: torch.Generator, dtype: torch.dtype
) -> torch.Tensor:
    vectors = torch.randn(count, 3, generator=generator, dtype=dtype)
    return vectors / torch.linalg.norm(vectors, dim=1, keepdim=True)


def sample_bloch_ball(
    count: int, generator: torch.Generator, dtype: torch.dtype
) -> torch.Tensor:
    """Draw Bloch vectors uniformly from the unit ball.

    Parameters
    ----------
    count : int
        Number of vectors.
    generator : torch.Generator
        CPU random generator.
    dtype : torch.dtype
        Real dtype of the result.

    Returns
    -------
    torch.Tensor
        Vectors of shape ``(count, 3)`` with ``|r| <= 1``.
    """
    directions = _unit_directions(count, generator, dtype)
    # A radius of U^(1/3) makes the density uniform in volume.
    radii = torch.rand(count, 1, generator=generator, dtype=dtype) ** (1.0 / 3.0)
    return directions * radii


def sample_bloch_sphere(
    count: int, generator: torch.Generator, dtype: torch.dtype
) -> torch.Tensor:
    """Draw Bloch vectors uniformly from the unit sphere (pure states).

    Parameters
    ----------
    count : int
        Number of vectors.
    generator : torch.Generator
        CPU random generator.
    dtype : torch.dtype
        Real dtype of the result.

    Returns
    -------
    torch.Tensor
        Unit vectors of shape ``(count, 3)``.
    """
    return _unit_directions(count, generator, dtype)


def sample_haar_two_qubit_states(
    count: int, generator: torch.Generator, dtype: torch.dtype
) -> torch.Tensor:
    """Draw Haar-random two-qubit pure states.

    Parameters
    ----------
    count : int
        Number of states.
    generator : torch.Generator
        CPU random generator.
    dtype : torch.dtype
        Real dtype that selects the complex precision.

    Returns
    -------
    torch.Tensor
        Normalized statevectors of shape ``(count, 4)``.
    """
    real = torch.randn(count, 4, generator=generator, dtype=dtype)
    imaginary = torch.randn(count, 4, generator=generator, dtype=dtype)
    vectors = torch.complex(real, imaginary).to(complex_dtype_for(dtype))
    return vectors / torch.linalg.norm(vectors, dim=1, keepdim=True)


def renyi2_entropy_bits(reduced: torch.Tensor) -> torch.Tensor:
    """Return the second-order Renyi entropy ``-log2 tr(rho_A^2)``.

    Parameters
    ----------
    reduced : torch.Tensor
        Reduced density matrices of shape ``(N, 2, 2)``.

    Returns
    -------
    torch.Tensor
        Entropies in bits, shape ``(N,)``.
    """
    return -torch.log2(torch.clamp(purity(reduced), min=1e-12))


def _require_keys(section: dict, keys: tuple[str, ...], where: str) -> None:
    missing = [key for key in keys if key not in section]
    if missing:
        raise KeyError(f"Config section '{where}' is missing required keys: {missing}")


def _classification_dataset(
    task: str, count: int, generator: torch.Generator, dtype: torch.dtype, cfg: dict
) -> StateDataset:
    if task == "purity":
        bloch = sample_bloch_ball(count, generator, dtype)
        metric = 0.5 * (1.0 + torch.sum(bloch**2, dim=1))
        labels = metric >= PURITY_THRESHOLD
        inputs = density_from_bloch(bloch)
    elif task == "entanglement_entropy":
        _require_keys(cfg["dataset"], ("entropy_threshold",), "dataset")
        states = sample_haar_two_qubit_states(count, generator, dtype)
        metric = renyi2_entropy_bits(reduced_state_first_qubit(states))
        labels = metric >= float(cfg["dataset"]["entropy_threshold"])
        inputs = density_from_statevectors(states)
    elif task in ("bloch_abs_z", "bloch_upper_middle_lower"):
        bloch = sample_bloch_sphere(count, generator, dtype)
        metric = bloch[:, 2]
        if task == "bloch_abs_z":
            labels = torch.abs(metric) >= 0.5
        else:
            labels = (metric >= 0.5) | ((metric >= -0.5) & (metric < 0.0))
        inputs = density_from_bloch(bloch)
    else:
        raise ValueError(f"Unknown classification task {task!r}.")
    return StateDataset(inputs=inputs, labels=labels.to(dtype), metric=metric)


def polynomial_target_values(target: str, lambdas: torch.Tensor) -> torch.Tensor:
    """Evaluate a Sec. 5.1 target function on ``lambda`` values.

    Parameters
    ----------
    target : str
        ``"lambda"``, ``"quartic"`` or ``"cos"``.
    lambdas : torch.Tensor
        Points in ``[-1, 1]``.

    Returns
    -------
    torch.Tensor
        Target values with the same shape as ``lambdas``.

    Raises
    ------
    ValueError
        If ``target`` is unknown.
    """
    if target == "lambda":
        return lambdas
    if target == "quartic":
        # Fig. 5 caption: 3 (lambda + 0.8) lambda (lambda - 0.5)^2 + 0.3.
        return 3.0 * (lambdas + 0.8) * lambdas * (lambdas - 0.5) ** 2 + 0.3
    if target == "cos":
        return torch.cos(lambdas)
    raise ValueError(f"Unknown polynomial target {target!r}.")


def _polynomial_dataset(dtype: torch.dtype, cfg: dict) -> StateDataset:
    _require_keys(cfg["dataset"], ("target", "grid_points"), "dataset")
    lambdas = torch.linspace(-1.0, 1.0, int(cfg["dataset"]["grid_points"]), dtype=dtype)
    targets = polynomial_target_values(cfg["dataset"]["target"], lambdas)
    return StateDataset(inputs=lambdas, labels=targets, metric=targets)


def generate_split(cfg: dict, split: str) -> StateDataset:
    """Generate one split of the configured task.

    Parameters
    ----------
    cfg : dict
        Resolved configuration with ``seed``, ``dtype`` and a ``dataset``
        section holding ``task`` and the split sizes.
    split : str
        ``"train"``, ``"validation"`` or ``"test"``. The polynomial task has
        only ``"train"``, the fixed ``lambda`` grid.

    Returns
    -------
    StateDataset
        The generated split, on CPU.

    Raises
    ------
    KeyError
        If a required config key is missing.
    ValueError
        If the task or split is unknown or unavailable for the task.
    """
    _require_keys(cfg, ("seed", "dataset"), "<root>")
    _require_keys(cfg["dataset"], ("task",), "dataset")
    task = cfg["dataset"]["task"]
    dtype = real_dtype_from_config(cfg)
    if task in REGRESSION_TASKS:
        if split != "train":
            raise ValueError(
                f"Task {task!r} has only the 'train' split, got {split!r}."
            )
        if task == "purity_regression":
            _require_keys(cfg["dataset"], ("train_size",), "dataset")
            generator = _split_generator(int(cfg["seed"]), split)
            bloch = sample_bloch_ball(
                int(cfg["dataset"]["train_size"]), generator, dtype
            )
            purity_values = 0.5 * (1.0 + torch.sum(bloch**2, dim=1))
            return StateDataset(
                inputs=density_from_bloch(bloch),
                labels=purity_values,
                metric=purity_values,
            )
        return _polynomial_dataset(dtype, cfg)
    if task not in CLASSIFICATION_TASKS:
        raise ValueError(f"Unknown task {task!r}.")
    size_key = {"train": "train_size", "validation": "val_size", "test": "test_size"}[
        split
    ]
    _require_keys(cfg["dataset"], (size_key,), "dataset")
    generator = _split_generator(int(cfg["seed"]), split)
    return _classification_dataset(
        task, int(cfg["dataset"][size_key]), generator, dtype, cfg
    )


def build_dataloader(cfg: dict, split: str) -> DataLoader:
    """Build a loader over one generated split.

    Training is full batch, as in the paper, so ``dataset.batch_size = null``
    gives one batch holding the whole split.

    Parameters
    ----------
    cfg : dict
        Resolved configuration; see :func:`generate_split`. ``dataset`` must also
        contain ``batch_size`` (an integer, or ``null`` for full batch).
    split : str
        ``"train"``, ``"validation"`` or ``"test"``.

    Returns
    -------
    torch.utils.data.DataLoader
        Loader yielding ``(inputs, labels)`` batches, unshuffled, on CPU.

    Raises
    ------
    KeyError
        If ``dataset.batch_size`` is missing.
    """
    _require_keys(cfg["dataset"], ("batch_size",), "dataset")
    dataset = generate_split(cfg, split)
    batch_size = cfg["dataset"]["batch_size"]
    if batch_size is None:
        batch_size = len(dataset.labels)
    return DataLoader(
        TensorDataset(dataset.inputs, dataset.labels),
        batch_size=int(batch_size),
        shuffle=False,
    )
