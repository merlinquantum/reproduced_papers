"""Classification task generators for the static-signal experiments.

The generators are ported from the authors' released code (Khan et al. 2025,
Zenodo DOI 10.5281/zenodo.15692099, CC-BY-4.0): ``QubitSensorsStatic/auxTasks.py``
(``BoundedProbUnif``, ``create_mc_unif_dataset``, ``create_mc_par_2D_dataset``,
``nonlinear_2D_dataset``) and the ``opt1DL`` task cell of
``QCSA_Qubits_Static_Zenodo.ipynb``. The numpy global-seed calls and sampling
order are kept identical so that the same seeds reproduce the authors' datasets.

Inputs are sensed phases ``theta`` (radians); labels are integer class indices.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations

import numpy as np

# Seed pairs used by the authors for every class (train seed, test seed).
AUTHOR_SEED_PAIRS = [
    [140850, 32754643],
    [695803, 12039856],
    [120930, 458749],
    [9865956, 89745983],
]

# Not in the authors' code: seeds of an extra validation split used for the
# leakage-free model selection of this reproduction (the authors select on test).
VALIDATION_SEEDS = [5550001, 5550002, 5550003, 5550004]
VALIDATION_SEED_PAIR = [271828, 3141592]


@dataclass
class TaskData:
    """Train and test inputs for one classification task.

    Attributes
    ----------
    name : str
        Task identifier.
    x_train, x_val, x_test : numpy.ndarray
        Inputs of shape ``(n_samples, input_dim)`` in radians. ``x_val`` is an
        extra split generated with :data:`VALIDATION_SEEDS` for leakage-free
        model selection.
    y_train, y_val, y_test : numpy.ndarray
        Integer labels of shape ``(n_samples,)``.
    num_classes : int
        Number of classes ``C``.
    class_intervals : list | None
        For 1D interval tasks, ``class_intervals[c]`` is the list of
        ``[low, high]`` intervals of class ``c`` (uniform class density).
        ``None`` for 2D tasks.
    bounds : list[float] | None
        Input domain for 1D tasks.
    info : dict
        Generator parameters recorded in run status files.
    """

    name: str
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    num_classes: int
    class_intervals: list | None = None
    bounds: list | None = None
    info: dict = field(default_factory=dict)


def _interval_pdf(intervals: list, x: float) -> float:
    for low, high in intervals:
        if low <= x <= high:
            return 1.0
    return 0.0


def _rejection_sample_intervals(
    intervals: list, bounds: list, seed: int, num_samples: int
) -> np.ndarray:
    """Port of ``BoundedProbUnif.rejection_sampler`` (same RNG call order)."""
    grid = np.linspace(bounds[0], bounds[1], 1000)
    dx = grid[1] - grid[0]
    pdf_grid = np.array([_interval_pdf(intervals, v) for v in grid])
    norm = np.sum(pdf_grid) * dx
    pmax = np.max(pdf_grid / norm)
    np.random.seed(seed)
    samples = np.zeros(num_samples)
    accepted = 0
    while accepted < num_samples:
        x = np.random.rand(1) * (bounds[1] - bounds[0]) + bounds[0]
        y = np.random.rand(1) * pmax
        if y <= _interval_pdf(intervals, x[0]) / norm:
            samples[accepted] = x[0]
            accepted += 1
    return samples


def interval_task_1d(
    num_regions: int,
    num_samples: int,
    start_spacing: float = 0.05,
    permutation_index: int = 0,
    bounds: tuple[float, float] = (0.0, np.pi / 4),
    equal_spacing: bool = False,
) -> TaskData:
    """Single-variable binary task of Figs. 2, 9, 12, 13 (authors' ``opt1DL``).

    Each class owns ``num_regions`` (``R``) non-contiguous intervals of the
    domain ``[0, pi/4]``; the two classes alternate. Interval lengths grow
    linearly from ``start_spacing`` of the half-domain (unequal task) or are
    all equal (``equal_spacing=True``, Sec. III B / App. B5).

    Parameters
    ----------
    num_regions : int
        Number of regions ``R`` per class.
    num_samples : int
        Samples per class in each split (authors: 6000).
    start_spacing : float
        Fraction of the half-domain given to the first region. Authors: 0.05.
        Default value is 0.05.
    permutation_index : int
        Index into ``itertools.permutations`` of the region order (authors: 0).
        Default value is 0.
    bounds : tuple of float
        Input domain. Default value is ``(0, pi/4)``.
    equal_spacing : bool
        Use regions of equal length ``delta = (pi/4) / (2R)``. Default value is False.

    Returns
    -------
    TaskData
        The task with train and test inputs.
    """
    if num_regions > 1 and not equal_spacing:
        increment = (
            2 * (1 - num_regions * start_spacing) / (num_regions * (num_regions - 1))
        )
        fractions = start_spacing + np.arange(num_regions) * increment
    else:
        fractions = np.full(num_regions, 1.0 / num_regions)
    half_width = (bounds[1] - bounds[0]) / 2
    spacing = half_width * fractions
    order = list(
        next(
            p
            for i, p in enumerate(permutations(range(num_regions)))
            if i == permutation_index
        )
    )
    spacing = spacing[order]

    low_class, high_class = [], []
    running = bounds[0]
    for width in spacing:
        low_class.append([running, running + width])
        running += width
        high_class.append([running, running + width])
        running += width
    class_intervals = [low_class, high_class]

    x_split, y_split = {}, {}
    for split in ("train", "validation", "test"):
        xs, ys = [], []
        for label, intervals in enumerate(class_intervals):
            if split == "validation":
                seed = VALIDATION_SEEDS[label]
            else:
                seed = AUTHOR_SEED_PAIRS[label][0 if split == "train" else 1]
            xs.append(
                _rejection_sample_intervals(intervals, list(bounds), seed, num_samples)
            )
            ys.append(np.full(num_samples, label))
        x_split[split] = np.concatenate(xs)[:, None]
        y_split[split] = np.concatenate(ys)

    return TaskData(
        name="interval_1d",
        x_train=x_split["train"],
        y_train=y_split["train"],
        x_val=x_split["validation"],
        y_val=y_split["validation"],
        x_test=x_split["test"],
        y_test=y_split["test"],
        num_classes=2,
        class_intervals=class_intervals,
        bounds=list(bounds),
        info={
            "num_regions": num_regions,
            "start_spacing": start_spacing,
            "equal_spacing": equal_spacing,
            "permutation_index": permutation_index,
            "num_samples_per_class": num_samples,
        },
    )


def _sample_parametric_2d(curves_x, curves_y, covariances, seed_pair, num_samples):
    """Port of the sampling loop of ``create_mc_par_2D_dataset`` for one split."""
    np.random.seed(seed_pair)
    data = np.zeros((len(curves_x), num_samples, 2))
    for label, (xs, ys, cov) in enumerate(zip(curves_x, curves_y, covariances)):
        for n in range(num_samples):
            index = np.random.randint(low=0, high=len(xs))
            noise = np.random.multivariate_normal(np.array([0, 0]), cov[:, :, index])
            data[label, n, 0] = xs[index] + noise[0]
            data[label, n, 1] = ys[index] + noise[1]
    labels = np.repeat(np.arange(len(curves_x)), num_samples)
    return data.reshape(-1, 2), labels


def _isotropic_covariances(thetas, sigma, ks):
    cov = np.zeros((2, 2, len(thetas)))
    for n, t in enumerate(thetas):
        value = 0.05 * sigma * np.exp(ks * t)
        cov[:, :, n] = np.array([[value, 0.0], [0.0, value]])
    return cov


def logspirals_task(num_samples: int, num_classes: int = 2) -> TaskData:
    """Binary (Fig. 3a) or 4-class (Fig. 3f) Logspirals task with authors' parameters.

    Parameters
    ----------
    num_samples : int
        Samples per class in each split (authors: 6000 binary, 3000 four-class).
    num_classes : int
        2 for ``logspirals``, 4 for ``logspirals_mc2``. Default value is 2.

    Returns
    -------
    TaskData
        Two-variable phase inputs ``(theta1, theta2)``.
    """
    if num_classes == 2:
        r0, r1, s0, s1, wn, k, ks, sigma = 0.0, 0.0, 0.1, -0.1, 2.5, 0.35, 0.0, 0.0025
        thetas = np.linspace(0, 2 * np.pi, 250)
        radii = [s0 * np.exp(k * thetas) + r0, s1 * np.exp(k * thetas) - r1]
        curves_x = [np.cos(wn * thetas) * r for r in radii]
        curves_y = [np.sin(wn * thetas) * r for r in radii]
        cov = _isotropic_covariances(thetas, sigma, ks)
        params = {
            "r0": r0,
            "r1": r1,
            "s0": s0,
            "s1": s1,
            "wN": wn,
            "k": k,
            "ks": ks,
            "sigma": sigma,
        }
    elif num_classes == 4:
        r0, r1, s0, s1, r2, r3, s2, s3 = (
            0.0,
            0.0,
            0.075,
            -0.085,
            0.175,
            0.2,
            0.075,
            -0.075,
        )
        wn, k, ks, sigma = 1.5, 0.35, 0.0, 0.0025
        t01 = np.linspace(0, 2.25 * np.pi, 250)
        t23 = np.linspace(0, 2.4 * np.pi, 250)
        radii = [
            s0 * np.exp(k * t01) + r0,
            s1 * np.exp(k * t01) - r1,
            s2 * np.exp(k * t23) + r2,
            s3 * np.exp(k * t23) - r3,
        ]
        angles = [wn * t01, wn * t01, wn * 0.5 * t23, wn * 0.5 * t23]
        curves_x = [np.cos(a) * r for a, r in zip(angles, radii)]
        curves_y = [np.sin(a) * r for a, r in zip(angles, radii)]
        cov = _isotropic_covariances(t01, sigma, ks)
        params = {
            "wN": wn,
            "k": k,
            "sigma": sigma,
            "s": [s0, s1, s2, s3],
            "r": [r0, r1, r2, r3],
        }
    else:
        raise ValueError(f"Logspirals supports 2 or 4 classes, got {num_classes}")

    covariances = [cov] * num_classes
    x_train, y_train = _sample_parametric_2d(
        curves_x, curves_y, covariances, AUTHOR_SEED_PAIRS[0], num_samples
    )
    x_val, y_val = _sample_parametric_2d(
        curves_x, curves_y, covariances, VALIDATION_SEED_PAIR, num_samples
    )
    x_test, y_test = _sample_parametric_2d(
        curves_x, curves_y, covariances, AUTHOR_SEED_PAIRS[1], num_samples
    )
    return TaskData(
        name="logspirals" if num_classes == 2 else "logspirals_mc2",
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        x_test=x_test,
        y_test=y_test,
        num_classes=num_classes,
        info={"params": params, "num_samples_per_class": num_samples},
    )


def build_task(task_cfg: dict) -> TaskData:
    """Build the task named in ``task_cfg['name']``.

    Parameters
    ----------
    task_cfg : dict
        Must contain ``name`` and ``num_samples_per_class``; 1D tasks also need
        ``num_regions``.

    Returns
    -------
    TaskData
        The generated task.

    Raises
    ------
    ValueError
        If the task name is unknown.
    """
    name = task_cfg["name"]
    num_samples = int(task_cfg["num_samples_per_class"])
    if name == "interval_1d":
        return interval_task_1d(
            num_regions=int(task_cfg["num_regions"]),
            num_samples=num_samples,
            start_spacing=float(task_cfg.get("start_spacing", 0.05)),
            permutation_index=int(task_cfg.get("permutation_index", 0)),
            equal_spacing=bool(task_cfg.get("equal_spacing", False)),
        )
    if name == "logspirals":
        return logspirals_task(num_samples, num_classes=2)
    if name == "logspirals_mc2":
        return logspirals_task(num_samples, num_classes=4)
    raise ValueError(f"Unknown task name: {name}")
