"""Post-hoc photonic analyses (utils/analyze_photonic.py) on synthetic rows."""

import sys
from math import comb

import numpy as np
import pandas as pd
from common import PROJECT_DIR

sys.path.insert(0, str(PROJECT_DIR / "utils"))
from analyze_photonic import (  # noqa: E402
    gram_class_effect,
    gram_classes,
    prepare,
    score_correlations,
)


def _rows(modality):
    rng = np.random.default_rng(0)
    records = []
    for index in range(40):
        photonic = modality == "photonic"
        records.append(
            {
                "circuit": "PhotonicMesh" if photonic else "YZ_CX",
                "dataset": "friedman_d5",
                "family": "friedman",
                "task": "regression",
                "method": "KRR",
                "kernel": "PQK" if index % 2 else "FQK",
                "measurement": "C12" if index % 2 else None,
                "num_qubits": 6 if photonic else 5,
                "num_photons": 2 + index % 3 if photonic else np.nan,
                "num_layers": 1 + index % 4,
                "param_alpha": 10.0 ** rng.uniform(-6, 0),
                "feature_width": rng.uniform(0.1, 3),
                "gram_train_offdiag_mean": [0.99999, 0.01, 0.5, 0.6][index % 4],
                "primary": 0.01 * (1 + index % 4),
                "primary_train": 0.001,
            }
        )
    rows = pd.DataFrame(records)
    # Make the error grow with the regularization, so the sign is known.
    rows["primary"] = rows["primary"] + rows["param_alpha"]
    return rows


def test_state_dimension_and_labels():
    photonic = prepare(_rows("photonic"), "photonic")
    expected = [comb(6 + n - 1, n) for n in photonic["num_photons"].astype(int)]
    assert photonic["state_dimension"].tolist() == expected
    assert set(photonic["kernel_label"]) == {"FQK", "PQK-C12"}
    gate = prepare(_rows("gate"), "gate")
    assert set(gate["state_dimension"]) == {2**5}
    assert gate["num_photons"].isna().all()


def test_gram_classes_and_their_error_ratio():
    rows = prepare(_rows("photonic"), "photonic")
    classes = gram_classes(rows)
    assert classes.tolist()[:4] == ["flat", "near_identity", "normal", "normal"]
    effect = gram_class_effect(rows).set_index(["kernel_label", "gram_class"])
    assert np.isclose(effect.loc[("FQK", "normal"), "error_ratio_to_normal_median"], 1)


def test_error_correlates_positively_with_planted_regularization():
    rows = prepare(_rows("photonic"), "photonic")
    correlations = score_correlations(rows)
    planted = correlations[correlations["variable"] == "regularization"]
    assert (planted["rho"] > 0.5).all()
