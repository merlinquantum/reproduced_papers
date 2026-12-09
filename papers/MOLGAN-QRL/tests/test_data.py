"""Tests for the sparse molecular dataset loader."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from lib.data import build_dataloader

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parent.parent
DEFAULTS = PROJECT_DIR / "configs" / "defaults.json"


@pytest.fixture
def cfg():
    return json.loads(DEFAULTS.read_text(encoding="utf-8"))


@pytest.mark.skipif(
    not (REPO_ROOT / "data/MOLGAN-QRL/qm9/qm9_sample.sparsedataset").exists(),
    reason="QM9 sample sparse dataset not acquired yet",
)
def test_build_dataloader_returns_verified_batch(cfg):
    data = build_dataloader(cfg, split="train")
    mols, smiles, _, a, x, _, f, _, _ = data.next_train_batch(cfg["batch_size"])
    assert a.shape == (cfg["batch_size"], data.vertexes, data.vertexes)
    assert x.shape == (cfg["batch_size"], data.vertexes)
    assert len(smiles) == cfg["batch_size"]
    # The paper's molecules have at most 9 heavy atoms.
    assert data.vertexes <= 9


def test_missing_dataset_raises_clear_error(tmp_path):
    cfg = {"mol_data": "nope.sparsedataset", "data_root": str(tmp_path)}
    with pytest.raises(FileNotFoundError):
        build_dataloader(cfg, split="train")
