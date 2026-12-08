"""Comparison rule of the MerLin photonic adaptation (utils/compare_photonic.py)."""

from __future__ import annotations

import sys

import pandas as pd
import pytest
from common import PROJECT_DIR

sys.path.insert(0, str(PROJECT_DIR / "utils"))

from compare_photonic import (  # noqa: E402
    best_by_kernel,
    comparison_table,
    plot_family_overview,
    plot_stage_a,
)


def _row(**values):
    base = {
        "seed_offset": 0,
        "dataset": "friedman_5",
        "family": "friedman",
        "variable": 5,
        "task": "regression",
        "method": "KRR",
        "measurement": None,
        "num_photons": None,
        "feature_width": 1.0,
        "higher_is_better": False,
    }
    base.update(values)
    base.setdefault("primary_train", base["primary"] / 2)
    base.setdefault("cv_objective", -base["primary"])
    return base


def _tables():
    gate = []
    # Gate-based: 3 circuits x layers {1, 2, 8}; FQK scores 0.10-0.30, PQK 0.20-0.40.
    for circuit_index, circuit in enumerate(("YZ_CX", "HighDim", "SeparableRx")):
        for layers in (1, 2, 8):
            # Layer 8 is the best layer of every circuit, outside the photonic grid.
            bonus = 0.10 if layers == 8 else 0.0
            for kernel, base in (("FQK", 0.10), ("PQK", 0.20)):
                gate.append(
                    _row(
                        kernel=kernel,
                        measurement=None if kernel == "FQK" else "XYZ1",
                        circuit=circuit,
                        num_layers=layers,
                        primary=base + 0.1 * circuit_index + 0.01 * layers - bonus,
                    )
                )
    gate.append(_row(kernel="classical", circuit=None, num_layers=None, primary=0.15))
    photonic = []
    for architecture in ("PhotonicMesh", "PhotonicBeamSplitter"):
        for photons in (2, 3):
            for layers in (1, 2):
                photonic.append(
                    _row(
                        kernel="FQK",
                        circuit=architecture,
                        num_photons=photons,
                        num_layers=layers,
                        # Best photonic FQK: 0.02, below every gate circuit.
                        primary=0.02 + 0.01 * layers + 0.1 * (photons - 2),
                    )
                )
                photonic.append(
                    _row(
                        kernel="PQK",
                        measurement="C1",
                        circuit=architecture,
                        num_photons=photons,
                        num_layers=layers,
                        # Best photonic PQK: 0.60, above every gate circuit.
                        primary=0.60 + 0.01 * layers,
                    )
                )
    return pd.DataFrame(photonic), pd.DataFrame(gate)


def test_verdicts_and_layer_grids():
    photonic, gate = _tables()
    per_encoding, comparison = comparison_table(photonic, gate, [1, 2])

    assert set(per_encoding["circuit"]) == {
        "PhotonicMesh-n2",
        "PhotonicMesh-n3",
        "PhotonicBeamSplitter-n2",
        "PhotonicBeamSplitter-n3",
    }
    paper = comparison[comparison["rule"] == "paper_best_test"].set_index(
        ["kernel", "gate_grid"]
    )
    fqk = paper.loc[("FQK", "gate_layers_all")]
    assert fqk["photonic_best"] == pytest.approx(0.03)
    assert fqk["verdict"] == "better"
    assert fqk["rbf"] == pytest.approx(0.15)
    # With all layers every gate circuit uses layer 8: 0.08, 0.18, 0.28.
    assert fqk["gate_min"] == pytest.approx(0.08)
    assert fqk["gate_max"] == pytest.approx(0.28)
    # On the photonic layer grid they use layer 1: 0.11, 0.21, 0.31.
    assert paper.loc[("FQK", "gate_layers_photonic"), "gate_min"] == pytest.approx(0.11)
    assert paper.loc[("FQK", "gate_layers_photonic"), "gate_max"] == pytest.approx(0.31)
    assert paper.loc[("PQK-C1", "gate_layers_all"), "verdict"] == "worse"
    assert set(paper["photonic_n_encodings"]) == {4}
    assert set(paper["gate_n_circuits"]) == {3}
    # FQK 0.03 beats all three gate circuits; PQK C1 0.61 beats none
    # (gate PQK with all layers: 0.18, 0.28, 0.38).
    assert fqk["gate_circuits_beaten"] == 3
    assert bool(fqk["reaches_gate_median"])
    assert paper.loc[("PQK-C1", "gate_layers_all"), "gate_circuits_beaten"] == 0
    assert not bool(paper.loc[("PQK-C1", "gate_layers_all"), "reaches_gate_median"])


def test_symmetric_photonic_summary():
    photonic, gate = _tables()
    _, comparison = comparison_table(photonic, gate, [1, 2])

    paper = comparison[comparison["rule"] == "paper_best_test"].set_index(
        ["kernel", "gate_grid"]
    )
    # FQK encodings at their best layer: 0.03 (2 photons) and 0.13 (3 photons)
    # for both architectures.
    fqk = paper.loc[("FQK", "gate_layers_all")]
    assert fqk["photonic_min"] == pytest.approx(0.03)
    assert fqk["photonic_median"] == pytest.approx(0.08)
    assert fqk["photonic_max"] == pytest.approx(0.13)
    # Lower MSE is better: photonic median 0.08 < gate median 0.18.
    assert bool(fqk["photonic_median_beats_gate_median"])
    pqk = paper.loc[("PQK-C1", "gate_layers_all")]
    assert pqk["photonic_min"] == pqk["photonic_max"] == pytest.approx(0.61)
    # Photonic median 0.61 > gate PQK median 0.28.
    assert not bool(pqk["photonic_median_beats_gate_median"])


def test_pnr_kernels_and_best_by_kernel():
    photonic, gate = _tables()
    pnr = photonic[photonic["measurement"] == "C1"].assign(
        measurement="N12", primary=lambda rows: rows["primary"] - 0.5
    )
    photonic = pd.concat([photonic, pnr], ignore_index=True)
    _, comparison = comparison_table(photonic, gate, [1, 2])

    paper = comparison[comparison["rule"] == "paper_best_test"].set_index(
        ["kernel", "gate_grid"]
    )
    # N12 maps to the gate PQK family; its best 0.11 is below the gate PQK
    # range 0.18-0.38, so it is better.
    assert paper.loc[("PQK-N12", "gate_layers_all"), "photonic_best"] == pytest.approx(
        0.11
    )
    assert paper.loc[("PQK-N12", "gate_layers_all"), "verdict"] == "better"
    wide = best_by_kernel(comparison)
    assert set(wide["rule"]) == {"paper_best_test", "fair_best_cv"}
    row = wide[wide["rule"] == "paper_best_test"].iloc[0]
    assert row["FQK"] == pytest.approx(0.03)
    assert row["PQK-C1"] == pytest.approx(0.61)
    assert row["PQK-N12"] == pytest.approx(0.11)


def test_unknown_photonic_measurement_fails():
    photonic, gate = _tables()
    with pytest.raises(ValueError, match="Unexpected photonic kernels"):
        comparison_table(photonic.replace({"measurement": {"C1": "N3"}}), gate, [1, 2])


def test_missing_gate_dataset_fails():
    photonic, gate = _tables()
    with pytest.raises(ValueError, match="No gate-based rows"):
        comparison_table(photonic, gate.assign(dataset="qfmnist_5"), [1, 2])


def test_plot_is_written(tmp_path):
    photonic, gate = _tables()
    per_encoding, _ = comparison_table(photonic, gate, [1, 2])
    path = tmp_path / "stage_a.png"
    plot_stage_a(per_encoding, gate, path, "test")
    assert path.stat().st_size > 0


def test_stage_a_plot_rejects_unstyled_photon_numbers(tmp_path):
    photonic, gate = _tables()
    per_encoding, _ = comparison_table(
        photonic.replace({"num_photons": {3: 5}}), gate, [1, 2]
    )
    with pytest.raises(ValueError, match="fills for"):
        plot_stage_a(per_encoding, gate, tmp_path / "stage_a.png", "test")


def test_family_overview_is_written(tmp_path):
    photonic, gate = _tables()
    # A second Friedman dataset gives the family panel two x positions.
    photonic = pd.concat(
        [photonic, photonic.assign(dataset="friedman_6", variable=6)], ignore_index=True
    )
    gate = pd.concat(
        [gate, gate.assign(dataset="friedman_6", variable=6)], ignore_index=True
    )
    _, comparison = comparison_table(photonic, gate, [1, 2])
    path = tmp_path / "families.png"
    # The fixture has no PNR kernels, so the PNR panel is left out.
    plot_family_overview(comparison, path, "test")
    assert path.stat().st_size > 0
