"""Restricted loading of the authors' pickled ``.npy`` files.

The authors store dicts (vowel dataset, per-step hardware data, simulation logs) as
pickled object arrays. ``numpy.load(allow_pickle=True)`` would execute arbitrary
globals, so this module unpickles with a whitelist limited to what a static
``pickletools`` scan of the files references: numpy array reconstruction,
``collections.OrderedDict`` and torch tensor rebuilding. Nested torch storages are
read with ``torch.load(..., weights_only=True)``.
"""

from __future__ import annotations

import collections
import io
import pickle
from pathlib import Path

import numpy as np
import torch
from numpy.lib import format as npy_format


def _torch_storage_from_bytes(payload: bytes):
    return torch.load(io.BytesIO(payload), weights_only=True)


_ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
    ("numpy._core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
    ("numpy.core.multiarray", "scalar"): np._core.multiarray.scalar,
    ("numpy._core.multiarray", "scalar"): np._core.multiarray.scalar,
    ("numpy", "ndarray"): np.ndarray,
    ("numpy", "dtype"): np.dtype,
    ("collections", "OrderedDict"): collections.OrderedDict,
    ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2,
    ("torch.storage", "_load_from_bytes"): _torch_storage_from_bytes,
}


class _WhitelistUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        try:
            return _ALLOWED[(module, name)]
        except KeyError:
            raise pickle.UnpicklingError(
                f"global {module}.{name} is not whitelisted"
            ) from None


def load_pickled_npy(path: str | Path):
    """Load a pickled object ``.npy`` file with the whitelist unpickler.

    Parameters
    ----------
    path : str or pathlib.Path
        File written by ``numpy.save`` of a Python object (0-d object array).

    Returns
    -------
    object
        The stored Python object (for the authors' files, a dict).

    Raises
    ------
    pickle.UnpicklingError
        If the file references a global outside the whitelist.
    ValueError
        If the file is not a pickled 0-d object array.
    """
    with Path(path).open("rb") as handle:
        version = npy_format.read_magic(handle)
        if version == (1, 0):
            shape, _, dtype = npy_format.read_array_header_1_0(handle)
        elif version == (2, 0):
            shape, _, dtype = npy_format.read_array_header_2_0(handle)
        else:
            raise ValueError(f"{path}: unsupported .npy format version {version}")
        if dtype != np.dtype(object) or shape != ():
            raise ValueError(
                f"{path} is not a pickled 0-d object array (dtype={dtype}, shape={shape})"
            )
        stored = _WhitelistUnpickler(handle).load()
    # numpy.save pickles the 0-d object array itself; unwrap the Python object.
    return stored.item() if isinstance(stored, np.ndarray) else stored
