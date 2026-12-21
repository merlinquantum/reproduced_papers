"""Tests for the transcribed paper tables and the quantities derived from them."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from lib.paper_reference import TABLE_I, pooled_score, row_reference, suite_size  # noqa: E402


def test_iris_row_counts_mutant_sample_pairs():
    reference = row_reference("iris")
    # The text (Sec. V-B) quotes 132 mutants for the Iris RA models; the table
    # totals are those mutants times a 12-sample suite.
    assert reference["suite_size"] == 12
    assert reference["mutants_new"] == 132
    assert reference["mutants_prior"] == 1204
    assert reference["per_operator_mutants"]["APC"] == 20
    assert reference["per_operator_mutants"]["ALD"] == 3
    assert reference["reduction_factor"] == pytest.approx(9.12, abs=0.005)


def test_iris_row_printed_scores_match_pooled_cells():
    reference = row_reference("iris")
    assert reference["pair_score_new"] == pytest.approx(
        reference["pair_score_new_printed"], abs=5e-5
    )
    assert reference["pair_score_prior"] == pytest.approx(
        reference["pair_score_prior_printed"], abs=5e-5
    )


def test_every_ra_row_implies_the_same_mutant_count_per_qubit_width():
    for (dataset, _, ansatz), (cells, _) in TABLE_I.items():
        if ansatz != "RA":
            continue
        mutants = sum(total for _, total in cells) // suite_size(cells)
        assert mutants == (132 if dataset == "iris" else 252)


def test_seven_table_i_rows_are_internally_inconsistent():
    mismatches = sum(
        abs(100 * pooled_score(cells) - printed) >= 0.01
        for cells, printed in TABLE_I.values()
    )
    assert mismatches == 7


def test_unknown_row_is_rejected():
    with pytest.raises(KeyError, match="no Table I/II pair"):
        row_reference("mnist")
