"""Importance tables of the E3 studies (utils/plot_importance.py)."""

import sys

import pandas as pd
import pytest
from common import PROJECT_DIR

sys.path.insert(0, str(PROJECT_DIR / "utils"))
from plot_importance import importance_medians, importance_table  # noqa: E402


def _photonic_rows():
    return pd.DataFrame(
        [
            {
                "study_id": f"friedman_d5|KRR|PQK|gaussian|{measurement}|PhotonicMesh|arch-tuned",
                "dataset": "friedman_d5",
                "family": "friedman",
                "task": "regression",
                "kernel": "PQK",
                "measurement": measurement,
                "method": "KRR",
                "circuit": "PhotonicMesh",
                "importance_alpha": 0.4,
                "importance_outer_gamma": 0.1,
                "importance_min_range": 0.15,
                "importance_max_range": 0.15,
                "importance_num_layers": 0.05,
                "importance_num_photons": 0.15,
            }
            for measurement in ("C1", "C12", "N1", "N12")
        ]
    )


def test_photonic_studies_report_the_photon_number():
    importances = importance_table(_photonic_rows())
    by_name = importances.groupby("hyperparameter")["importance"].first()
    assert set(by_name.index) == {"lambda", "gamma", "w_e", "n_layers", "n_photons"}
    assert by_name["w_e"] == pytest.approx(0.3)
    assert by_name["n_photons"] == pytest.approx(0.15)
    assert set(importances["measurement"]) == {"C1", "C12", "N1", "N12"}

    # The four measurements are pooled into one PQK box per dataset.
    medians = importance_medians(importances).set_index("hyperparameter")
    assert medians.loc["n_photons", "n"] == 4
    assert medians.loc["lambda", "rank_of_median"] == 1


def test_importances_must_sum_to_one():
    rows = _photonic_rows()
    rows.loc[0, "importance_alpha"] = 0.9
    with pytest.raises(ValueError, match="sum to"):
        importance_table(rows)
