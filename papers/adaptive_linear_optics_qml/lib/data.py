"""Problem instances: seeded Haar-random adaptive interferometers.

The paper uses no dataset. Its claims hold for arbitrary interferometers
("general interferometers", Sec. 3.2), so the experiments draw
Haar-random instances. Nothing is read from disk, and the shared data root
(``DATA_DIR`` / ``--data-root``) is not used by E1-E7.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .adaptive import AdaptiveInterferometer, make_device

# Offset between the seeds of the two interferometers U and V of an overlap
# pair, so that they are independent draws.
SECOND_DEVICE_SEED_OFFSET = 1_000_003


@dataclass(frozen=True)
class InstancePair:
    """Two independent adaptive interferometers U and V with the same (m, n, k)."""

    num_modes: int
    num_photons: int
    num_adaptive: int
    seed: int
    device_u: AdaptiveInterferometer
    device_v: AdaptiveInterferometer


def make_instance_pair(
    num_modes: int, num_photons: int, num_adaptive: int, seed: int, family: str
) -> InstancePair:
    """Build the seeded pair (U, V) of one adaptivity family for one grid point and seed."""
    return InstancePair(
        num_modes=num_modes,
        num_photons=num_photons,
        num_adaptive=num_adaptive,
        seed=seed,
        device_u=make_device(num_modes, num_photons, num_adaptive, seed, family),
        device_v=make_device(
            num_modes,
            num_photons,
            num_adaptive,
            seed + SECOND_DEVICE_SEED_OFFSET,
            family,
        ),
    )


def build_dataloader(
    cfg: dict, split: str
) -> Iterator[tuple[np.ndarray, list[InstancePair]]]:
    """Yield one batch of instance pairs per (m, n, k) grid point.

    Parameters
    ----------
    cfg : dict
        Resolved configuration with ``cfg["instances"]["grid"]`` (a list of
        ``[m, n, k]``), ``cfg["instances"]["seeds"]`` (a list of int) and
        ``cfg["instances"]["family"]`` (``"full_prefix"`` or ``"last_outcome"``,
        see ``lib.adaptive.make_device``).
    split : str
        Must be ``"instances"``. The paper has no train/test split.

    Yields
    ------
    tuple of (numpy.ndarray, list of InstancePair)
        The stacked U_0 matrices of the U devices, with shape
        ``(len(seeds), m, m)``, and the instance pairs in seed order.

    Raises
    ------
    KeyError
        If ``instances.grid``, ``instances.seeds`` or ``instances.family`` is missing.
    ValueError
        If ``split`` is not ``"instances"`` or a grid entry is not a triple.
    """
    if split != "instances":
        raise ValueError(f"Only the 'instances' split exists; got {split!r}")
    instance_cfg = cfg["instances"]
    grid = instance_cfg["grid"]
    seeds = [int(seed) for seed in instance_cfg["seeds"]]
    family = instance_cfg["family"]
    if not seeds:
        raise ValueError("instances.seeds must be a nonempty list")
    for entry in grid:
        if len(entry) != 3:
            raise ValueError(f"Grid entries must be [m, n, k]; got {entry}")
        num_modes, num_photons, num_adaptive = (int(value) for value in entry)
        pairs = [
            make_instance_pair(num_modes, num_photons, num_adaptive, seed, family)
            for seed in seeds
        ]
        stacked = np.stack([pair.device_u.stage_unitary(0, ()) for pair in pairs])
        yield stacked, pairs
