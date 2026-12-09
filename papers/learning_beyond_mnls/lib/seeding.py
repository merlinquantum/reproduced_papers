"""Keyed random streams.

Every random draw in this reproduction comes from a stream keyed by
``(seed, purpose, experiment, grid point, repetition, ...)``. Keys are hashed
into a ``numpy.random.SeedSequence`` spawn key, so adding a grid point or a
repetition never changes the draws of existing ones (LOG.md, Synthetic Data
Specification, Seeding).
"""

from __future__ import annotations

import zlib

import numpy as np


def _key_to_int(key: object) -> int:
    """Map one stream key to a non-negative integer.

    Integers are used as they are. Floats and strings are hashed through their
    ``repr`` so that, for example, ``0.5`` and ``"0.5"`` give different keys.
    """
    if isinstance(key, (bool, np.bool_)):
        raise TypeError("Boolean stream keys are ambiguous; use an int or str")
    if isinstance(key, (int, np.integer)):
        if key < 0:
            raise ValueError(f"Stream key must be non-negative, got {key}")
        return int(key)
    return zlib.crc32(repr(key).encode("utf-8"))


def stream(seed: int, *keys: object) -> np.random.Generator:
    """Return a generator for one keyed stream.

    Parameters
    ----------
    seed : int
        Top-level configuration seed.
    *keys : object
        Stream path, for example ``("data", "e1", M, p, repetition)``. The first
        key separates data draws from model draws.

    Returns
    -------
    numpy.random.Generator
        PCG64 generator, independent of every other key path.
    """
    spawn_key = tuple(_key_to_int(key) for key in keys)
    return np.random.Generator(
        np.random.PCG64(np.random.SeedSequence(seed, spawn_key=spawn_key))
    )
