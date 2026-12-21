from __future__ import annotations

import json
import pickle

import numpy as np
import pytest
import torch
from common import PROJECT_DIR
from multiphoton_qml_scaling.lib.data import build_dataloader, split_indices
from multiphoton_qml_scaling.lib.safe_pickle import load_pickled_npy
from numpy.lib import format as npy_format


def test_authors_split_is_first_26_per_class():
    train, test = split_indices({"split": "authors", "split_seed": None})
    assert train.size == 182 and test.size == 77
    assert train[:26].tolist() == list(range(26)) and test[:11].tolist() == list(
        range(26, 37)
    )


def test_random_split_is_balanced_and_disjoint():
    train, test = split_indices({"split": "random_balanced", "split_seed": 1})
    assert set(train).isdisjoint(test) and len(set(train) | set(test)) == 259
    assert np.bincount(train // 37).tolist() == [26] * 7


def test_vowel_minibatch_shape():
    cfg = json.loads((PROJECT_DIR / "configs" / "defaults.json").read_text())
    cfg["data_root"] = None
    try:
        loader = build_dataloader(cfg, split="train")
    except FileNotFoundError:
        pytest.skip("vowel dataset not available")
    x, y = next(loader)
    assert x.shape == (35, 12) and torch.bincount(y).tolist() == [5] * 7


class _Malicious:
    def __reduce__(self):
        import os

        return (os.getcwd, ())


def test_unpickler_rejects_unlisted_globals(tmp_path):
    path = tmp_path / "bad.npy"
    with path.open("wb") as handle:
        npy_format.write_array_header_1_0(
            handle, {"descr": "|O", "fortran_order": False, "shape": ()}
        )
        pickle.dump(np.array(_Malicious(), dtype=object), handle)
    with pytest.raises(pickle.UnpicklingError):
        load_pickled_npy(path)
