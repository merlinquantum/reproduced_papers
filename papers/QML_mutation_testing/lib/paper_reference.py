"""Reference values from Andrews & Mishra (2026), arXiv:2605.00107v1.

Tables I and II are transcribed cell by cell as printed. Every quantity the
reproduction compares against (mutant counts, reduction factors, mutation
scores) is derived here from those cells, so no paper number is retyped
elsewhere.

How the tables count. Each cell is ``killed/total``, and in every QNN row the
totals of all operators share one common factor. For the 4-qubit
RealAmplitudes rows that factor divided out leaves exactly 132 mutants, the
count the paper's text gives for its Iris RA models (Sec. V-B). The totals are
therefore (mutant, test-suite sample) pairs: ``total = mutants * suite size``,
and the printed mutation score is the fraction of such pairs whose
prediction changed, not the fraction of whole mutants killed. The common
factor is that row's suite size (12 for Iris / ZFM / RA).
"""

from __future__ import annotations

from functools import reduce
from math import gcd

NEW_OPERATORS = ("APC", "DFC", "APGC", "LS", "ILS", "ALA", "ALD")
PRIOR_OPERATORS = ("ADD", "DELETE", "CHANGE")

# Table I, QNN rows: (killed, total) per operator in NEW_OPERATORS order, and
# the printed mutation score in percent.
TABLE_I = {
    ("iris", "ZFM", "RA"): (
        [(139, 240), (162, 240), (729, 960), (24, 36), (31, 36), (29, 36), (20, 36)],
        71.59,
    ),
    ("iris", "ZFM", "SU2"): (
        [
            (360, 380),
            (247, 380),
            (1769, 3040),
            (29, 57),
            (131, 285),
            (31, 57),
            (47, 57),
        ],
        56.38,
    ),
    ("iris", "ZZFM", "RA"): (
        [(214, 340), (209, 340), (910, 1360), (35, 51), (31, 51), (29, 51), (32, 51)],
        65.06,
    ),
    ("iris", "ZZFM", "SU2"): (
        [
            (312, 320),
            (218, 320),
            (2420, 2560),
            (29, 48),
            (124, 240),
            (32, 48),
            (24, 48),
        ],
        80.92,
    ),
    ("wine", "ZFM", "RA"): (
        [(99, 360), (231, 360), (1351, 1440), (9, 27), (15, 27), (14, 27), (16, 27)],
        83.09,
    ),
    ("wine", "ZFM", "SU2"): (
        [
            (334, 600),
            (371, 600),
            (4800, 4800),
            (31, 45),
            (133, 225),
            (32, 45),
            (35, 45),
        ],
        90.19,
    ),
    ("wine", "ZZFM", "RA"): (
        [(105, 320), (209, 320), (1264, 1280), (17, 24), (13, 24), (16, 24), (13, 24)],
        88.20,
    ),
    ("wine", "ZZFM", "SU2"): (
        [(53, 80), (54, 80), (640, 640), (4, 6), (17, 30), (5, 6), (6, 6)],
        91.86,
    ),
    ("breast_cancer", "ZFM", "RA"): (
        [(112, 640), (106, 640), (2560, 2560), (5, 48), (1, 48), (0, 48), (3, 48)],
        75.08,
    ),
    ("breast_cancer", "ZFM", "SU2"): (
        [(178, 640), (117, 640), (5118, 5120), (2, 48), (16, 240), (1, 48), (1, 48)],
        80.20,
    ),
    ("breast_cancer", "ZZFM", "RA"): (
        [(112, 560), (491, 560), (2240, 2240), (10, 42), (4, 42), (18, 42), (3, 42)],
        88.61,
    ),
    ("breast_cancer", "ZZFM", "SU2"): (
        [(208, 440), (214, 440), (3520, 3520), (13, 33), (68, 165), (17, 33), (8, 33)],
        86.79,
    ),
}

# Table II, ZFeatureMap / RealAmplitudes rows: (killed, total) for ADD,
# DELETE, CHANGE, and the printed mutation score in percent.
TABLE_II = {
    ("iris", "ZFM", "RA"): ([(4808, 13500), (98, 300), (283, 648)], 35.92),
    ("wine", "ZFM", "RA"): ([(8186, 21465), (128, 477), (465, 1134)], 38.04),
    ("breast_cancer", "ZFM", "RA"): ([(1672, 38160), (8, 848), (88, 2016)], 4.31),
}

# Per-mutant generation times quoted in Sec. V-B for the Iris models (s).
GENERATION_TIME_PER_MUTANT_S = {"new": 0.00025, "prior": 0.00032}

# Shots per evaluation stated in Sec. V-C ("run under 1,000 shots").
PAPER_SHOTS = 1000


def suite_size(cells: list[tuple[int, int]]) -> int:
    """Return the common factor of a row's totals, i.e. its test-suite size."""
    return reduce(gcd, [total for _, total in cells])


def pooled_score(cells: list[tuple[int, int]]) -> float:
    """Return killed / total pooled over the given cells."""
    return sum(killed for killed, _ in cells) / sum(total for _, total in cells)


def row_reference(dataset: str, feature_map: str = "ZFM", ansatz: str = "RA") -> dict:
    """Return the paper's comparison targets for one dataset / model row.

    Parameters
    ----------
    dataset : str
        ``"iris"``, ``"wine"`` or ``"breast_cancer"``.
    feature_map : str
        ``"ZFM"`` or ``"ZZFM"``. Default value is ``"ZFM"``.
    ansatz : str
        ``"RA"`` or ``"SU2"``. Default value is ``"RA"``.

    Returns
    -------
    dict
        Per-operator ``(killed, total)`` pairs and mutant counts, the suite
        size, mutant totals for both families, the reduction factor, and the
        pooled per-pair mutation scores as printed and as recomputed.

    Raises
    ------
    KeyError
        If Table II has no row for the requested configuration.
    """
    key = (dataset, feature_map, ansatz)
    if key not in TABLE_II:
        raise KeyError(f"the paper has no Table I/II pair for {'/'.join(key)}")
    new_cells, new_printed = TABLE_I[key]
    prior_cells, prior_printed = TABLE_II[key]
    size = suite_size(new_cells)
    if suite_size(prior_cells) % size:
        raise ValueError(
            f"Table II totals for {key} are not multiples of the suite size {size}"
        )
    per_operator = dict(zip(NEW_OPERATORS, new_cells)) | dict(
        zip(PRIOR_OPERATORS, prior_cells)
    )
    mutants_new = sum(total for _, total in new_cells) // size
    mutants_prior = sum(total for _, total in prior_cells) // size
    return {
        "row": "/".join(key),
        "suite_size": size,
        "per_operator_pairs": per_operator,
        "per_operator_mutants": {
            op: total // size for op, (_, total) in per_operator.items()
        },
        "mutants_new": mutants_new,
        "mutants_prior": mutants_prior,
        "reduction_factor": mutants_prior / mutants_new,
        "pair_score_new_printed": new_printed / 100,
        "pair_score_prior_printed": prior_printed / 100,
        "pair_score_new": pooled_score(new_cells),
        "pair_score_prior": pooled_score(prior_cells),
    }
