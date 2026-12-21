"""PQK design analysis (paper Table 1, Table G1, Figs. 9, G19-G22) on synthetic rows."""

import sys

import numpy as np
import pandas as pd
import pytest
from common import PROJECT_DIR

sys.path.insert(0, str(PROJECT_DIR / "utils"))
from analyze_pqk_design import (  # noqa: E402
    MEASUREMENTS,
    OUTER_KERNELS,
    PHOTONIC_DESIGN_MEASUREMENTS,
    design_for,
    gram_distance_matrix,
    ordered_gram_rows,
    plot_gram_analysis,
    plot_scores_per_operator,
    projected_feature_matrix,
    table1,
    table_g1,
)

CIRCUITS = ("YZ_CX", "HighDim")
# Photonic encodings: (architecture, photon number).
PHOTONIC_ENCODINGS = (
    ("PhotonicBeamSplitter", 3),
    ("PhotonicMesh", 2),
    ("PhotonicBeamSplitter", 2),
    ("PhotonicMesh", 3),
)


def _synthetic_rows(dataset="qfmnist_d8", task="regression", seed=0, photonic=False):
    rng = np.random.default_rng(seed)
    measurements = PHOTONIC_DESIGN_MEASUREMENTS if photonic else MEASUREMENTS
    encodings = PHOTONIC_ENCODINGS if photonic else [(c, None) for c in CIRCUITS]
    best = "N12" if photonic else "XYZ12"
    records = []
    index = 0
    for outer_kernel in OUTER_KERNELS:
        for measurement in measurements:
            for circuit, photons in encodings:
                for layers in (2, 1):
                    records.append(
                        {
                            "study_index": index,
                            "dataset": dataset,
                            "task": task,
                            "circuit": circuit,
                            "num_photons": photons,
                            "outer_kernel": outer_kernel,
                            "measurement": measurement,
                            "num_layers": layers,
                            "param_C": rng.uniform(0.1, 10),
                            "param_epsilon": rng.uniform(0.01, 0.1),
                            "param_outer_gamma": rng.uniform(0.1, 2)
                            if outer_kernel == "gaussian"
                            else np.nan,
                            "param_outer_length_scale": rng.uniform(0.1, 2)
                            if outer_kernel != "gaussian"
                            else np.nan,
                            "param_outer_alpha": rng.uniform(0.1, 2)
                            if outer_kernel == "rationalquadratic"
                            else np.nan,
                            "feature_width": rng.uniform(0.1, 3),
                            # The P 1+2 (photonic: N12) operator scores best
                            # (lowest MSE).
                            "score": rng.uniform(0.01, 0.02)
                            if measurement == best
                            else rng.uniform(0.02, 0.1),
                        }
                    )
                    index += 1
    return pd.DataFrame(records)


def test_table1_finds_the_planted_operator_effect():
    table = table1(_synthetic_rows())
    assert len(table) == len(OUTER_KERNELS) + len(MEASUREMENTS)
    best = table[table["choice"] == "XYZ12"].iloc[0]
    assert best["rho"] < -0.2 and best["p_value"] < 0.05
    assert best["paper_rho"] == pytest.approx(-0.139)


def test_table_g1_lists_every_pair_per_outer_kernel():
    table = table_g1(_synthetic_rows())
    # Regression variables: n_layers, C, epsilon, outer parameters, w_e, score.
    counts = table.groupby("outer_kernel").size().to_dict()
    assert counts == {"gaussian": 15, "matern": 15, "rationalquadratic": 21}


def test_photonic_design_uses_its_operators_and_the_photon_number():
    rows = _synthetic_rows(photonic=True)
    assert design_for(rows).photonic
    table = table1(rows)
    assert len(table) == len(OUTER_KERNELS) + len(PHOTONIC_DESIGN_MEASUREMENTS)
    best = table[table["choice"] == "N12"].iloc[0]
    assert best["rho"] < -0.2 and best["p_value"] < 0.05
    assert table["paper_rho"].isna().all()
    # n_layers, C, n_photons, epsilon, outer parameters, w_e, score.
    counts = table_g1(rows).groupby("outer_kernel").size().to_dict()
    assert counts == {"gaussian": 21, "matern": 21, "rationalquadratic": 28}

    ordered = ordered_gram_rows(rows, "gaussian")
    first_block = ordered.iloc[:8][["circuit", "num_photons", "num_layers"]]
    assert list(first_block.itertuples(index=False, name=None)) == [
        ("PhotonicMesh", 2, 1),
        ("PhotonicMesh", 2, 2),
        ("PhotonicMesh", 3, 1),
        ("PhotonicMesh", 3, 2),
        ("PhotonicBeamSplitter", 2, 1),
        ("PhotonicBeamSplitter", 2, 2),
        ("PhotonicBeamSplitter", 3, 1),
        ("PhotonicBeamSplitter", 3, 2),
    ]
    assert set(ordered.iloc[:8]["measurement"]) == {"C1"}

    mixed = pd.concat([rows, _synthetic_rows()])
    with pytest.raises(ValueError, match="mix gate-based and photonic"):
        design_for(mixed)


def test_gram_distance_is_the_mean_squared_entry_difference():
    ones = np.ones((3, 3))
    identity = np.eye(3)
    distances = gram_distance_matrix(np.stack([ones, identity, ones]))
    assert distances[0, 1] == pytest.approx(6 / 9)
    assert distances[0, 2] == pytest.approx(0.0)
    assert np.allclose(distances, distances.T)


def test_projected_features_invert_the_gaussian_kernel():
    features = np.array([[0.0, 2.0], [2.0, 0.0]])
    gamma = 0.7
    assert np.allclose(
        projected_feature_matrix(np.exp(-gamma * features), gamma), features
    )


@pytest.mark.parametrize("photonic", [False, True])
def test_figures_are_written(tmp_path, photonic):
    rows = _synthetic_rows(photonic=photonic)
    plot_scores_per_operator(
        rows, ["qfmnist_d8"], "test", "test scope", tmp_path / "g19.png"
    )
    rng = np.random.default_rng(1)
    for outer_kernel in OUTER_KERNELS:
        ordered = ordered_gram_rows(rows, outer_kernel)
        points = rng.normal(size=(len(ordered), 6, 2))
        grams = np.exp(
            -np.square(points[:, :, None, :] - points[:, None, :, :]).sum(-1)
        )
        plot_gram_analysis(
            ordered,
            grams,
            outer_kernel,
            "test",
            "test scope",
            tmp_path / f"{outer_kernel}.png",
        )
    assert len(list(tmp_path.glob("*.png"))) == 4
