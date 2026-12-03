"""Reference values transcribed from Sim, Johnson & Aspuru-Guzik (arXiv:1905.10876v1).

Tables are quoted as printed (two decimals). Orderings are the x-axis labels
of the figures, which the paper sorts by the L = 1 descriptor value. Values
read off plots are marked ``approx`` and only used for qualitative checks.
"""

from __future__ import annotations

# Table II (n = 4, L = 1): circuit -> (Expr, Ent).
TABLE_II = {
    "3": (0.24, 0.34),
    "4": (0.13, 0.47),
    "5": (0.06, 0.41),
    "6": (0.004, 0.78),
    "7": (0.10, 0.33),
    "8": (0.09, 0.39),
    "13": (0.05, 0.61),
    "14": (0.01, 0.66),
    "16": (0.26, 0.35),
    "17": (0.14, 0.45),
    "18": (0.24, 0.44),
    "19": (0.08, 0.59),
}
TABLE_II_CRZ_CRX_PAIRS = (
    ("3", "4"),
    ("5", "6"),
    ("7", "8"),
    ("13", "14"),
    ("16", "17"),
    ("18", "19"),
)

# Table III (n = 4, Fig. 5 circuits): configuration -> (Expr, Ent).
TABLE_III = {"nn": (0.087, 0.67), "cb": (0.015, 0.80), "aa": (0.011, 0.80)}

# Fig. 1c (single qubit, 75 bins): D_KL above each histogram.
FIG1_KL = {"idle": 4.30, "a": 0.22, "b": 0.02, "haar": 0.007}

# Fig. 3 x-axis: decreasing Expr (D_KL) at n = 4, L = 1.
FIG3_ORDER_L1 = (
    "9",
    "1",
    "2",
    "16",
    "3",
    "18",
    "10",
    "12",
    "15",
    "17",
    "4",
    "11",
    "7",
    "8",
    "19",
    "5",
    "13",
    "14",
    "6",
)
# Fig. 4 x-axis: increasing Ent at n = 4, L = 1.
FIG4_ORDER_L1 = (
    "1",
    "7",
    "3",
    "16",
    "8",
    "5",
    "18",
    "17",
    "4",
    "10",
    "19",
    "13",
    "12",
    "14",
    "11",
    "6",
    "2",
    "15",
    "9",
)

# Fig. 7 x-axes (L = 1 ordering): decreasing Expr, increasing Ent.
FIG7_EXPR_ORDER = {
    6: (
        "9",
        "2",
        "1",
        "3",
        "16",
        "18",
        "10",
        "12",
        "4",
        "11",
        "15",
        "7",
        "17",
        "13",
        "8",
        "19",
        "5",
        "14",
        "6",
    ),
    8: (
        "9",
        "2",
        "3",
        "16",
        "1",
        "10",
        "18",
        "12",
        "17",
        "7",
        "11",
        "15",
        "4",
        "8",
        "19",
        "13",
        "5",
        "14",
        "6",
    ),
}
FIG7_ENT_ORDER = {
    6: (
        "1",
        "7",
        "16",
        "3",
        "13",
        "8",
        "18",
        "17",
        "5",
        "4",
        "10",
        "14",
        "19",
        "12",
        "11",
        "15",
        "2",
        "6",
        "9",
    ),
    8: (
        "1",
        "3",
        "16",
        "7",
        "18",
        "8",
        "17",
        "10",
        "4",
        "5",
        "19",
        "13",
        "12",
        "14",
        "11",
        "2",
        "15",
        "6",
        "9",
    ),
}

# Fig. 4 digitized from a 600 dpi render of page 10 (pixel rows 125 -> 1.0 and
# 609 -> 0.0, read by eye; about +-0.02). Circuit -> Ent for L = 1..5. The L = 1
# readings reproduce Table II to within 0.005, which calibrates the reading.
FIG4_DIGITIZED_APPROX = {
    "1": (0.0, 0.0, 0.0, 0.0, 0.0),
    "7": (0.329, 0.519, 0.620, 0.678, 0.723),
    "3": (0.343, 0.494, 0.585, 0.638, 0.684),
    "16": (0.347, 0.498, 0.585, 0.638, 0.684),
    "8": (0.393, 0.560, 0.657, 0.711, 0.754),
    "5": (0.411, 0.690, 0.795, 0.845, 0.862),
    "18": (0.438, 0.616, 0.711, 0.762, 0.804),
    "17": (0.452, 0.579, 0.655, 0.705, 0.754),
    "4": (0.473, 0.589, 0.661, 0.711, 0.756),
    "10": (0.537, 0.713, 0.787, 0.835, 0.845),
    "19": (0.593, 0.723, 0.787, 0.845, 0.855),
    "13": (0.607, 0.758, 0.818, 0.855, 0.862),
    "12": (0.649, 0.742, 0.787, 0.824, 0.841),
    "14": (0.661, 0.810, 0.862, 0.886, 0.876),
    "11": (0.731, 0.787, 0.824, 0.866, 0.866),
    "6": (0.779, 0.866, 0.876, 0.890, 0.876),
    "2": (0.808, 0.808, 0.870, 0.876, 0.870),
    "15": (0.820, 0.870, 0.876, 0.890, 0.876),
    "9": (1.0, 1.0, 1.0, 0.731, 0.808),
}

# Sec. III A text: approximate L = 1 values.
TEXT_CIRCUIT_9_EXPR_L1 = 0.68

# Fig. 8 (circuit 6, L = 1), approx converged values at 10^4 pairs.
FIG8_CONVERGED_APPROX = {
    4: {"ent": 0.780, "expr": 0.003},
    8: {"ent": 0.9627, "expr": 0.0001},
}

# App. C / Fig. 9: Haar-sample bias floor at n = 4, 5000 pairs (mean of 5 sets).
HAAR_BIAS_FLOOR_N4 = 0.0039

# Rounding half-width of the two-decimal table entries.
TABLE_ROUNDING = 0.005
