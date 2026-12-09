"""Tests for the chemistry reward metrics on known molecules."""

from __future__ import annotations

import pytest
from lib.reward import MolecularMetrics, nvu_count

rdkit = pytest.importorskip("rdkit")

from rdkit import Chem  # noqa: E402


@pytest.fixture
def mols():
    # "not_a_molecule" fails RDKit parsing and yields None, as generated
    # invalid molecules do; passing None itself raises in modern rdkit.
    return [
        Chem.MolFromSmiles(s) for s in ["CCO", "c1ccccc1", "CCO", "not_a_molecule", ""]
    ]


def test_valid_scores(mols):
    scores = MolecularMetrics.valid_scores(mols)
    assert scores[0] == 1.0 and scores[1] == 1.0
    assert scores[3] == 0.0 and scores[4] == 0.0


def test_unique_total_score(mols):
    # 3 valid molecules (CCO twice, benzene once), 2 unique -> 2/3.
    assert MolecularMetrics.unique_total_score(mols) == pytest.approx(2 / 3)


def test_qed_scores(mols):
    scores = MolecularMetrics.quantitative_estimation_druglikeness_scores(mols)
    assert scores[0] > 0 and scores[3] == 0


def test_nvu_count():
    mols = [Chem.MolFromSmiles(s) for s in ["CCO", "CCO", "CCC", "not_a_molecule"]]
    # Distinct valid molecules: CCO and CCC.
    assert nvu_count(mols) == 2


def test_nvu_count_all_unique():
    mols = [Chem.MolFromSmiles(s) for s in ["CCO", "CCC", "CCN"]]
    assert nvu_count(mols) == 3
