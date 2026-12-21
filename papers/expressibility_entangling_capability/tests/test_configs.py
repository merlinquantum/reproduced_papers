"""Every named config overlays defaults.json and expands to a valid grid."""

from __future__ import annotations

from copy import deepcopy

import pytest
from common import PROJECT_DIR, load_project_defaults
from lib.circuits import HAAR_SAMPLER_ID, build_circuit
from lib.data import grid_specs
from lib.photonic_merlin import (
    REFERENCE_TEMPLATES,
    build_photonic_circuit,
    photonic_grid_specs,
)
from lib.runner import PHOTONIC_BACKEND

from runtime_lib.config import deep_update, load_config

CONFIG_PATHS = sorted((PROJECT_DIR / "configs").glob("*.json"))


@pytest.mark.parametrize("config_path", CONFIG_PATHS, ids=lambda path: path.stem)
def test_config_builds_every_grid_point(config_path):
    cfg = deep_update(deepcopy(load_project_defaults()), load_config(config_path))
    if cfg["backend"] == PHOTONIC_BACKEND:
        specs = photonic_grid_specs(cfg)
        assert specs, "empty experiment grid"
        assert config_path.stem.endswith("_merlin"), (
            "MerLin configs carry the _merlin suffix"
        )
        for spec in specs:
            if spec.template not in REFERENCE_TEMPLATES:
                build_photonic_circuit(spec.template, spec.n_modes, spec.layers)
    else:
        specs = grid_specs(cfg)
        assert specs, "empty experiment grid"
        for spec in specs:
            if spec.circuit_id != HAAR_SAMPLER_ID:
                build_circuit(spec.circuit_id, spec.n_qubits, spec.layers)
    assert cfg["descriptors"]["n_bins"] == 75
    assert len(cfg["descriptors"]["seeds"]) == len(set(cfg["descriptors"]["seeds"]))


def test_paper_accurate_configs_use_paper_sample_size():
    for config_path in CONFIG_PATHS:
        if not config_path.stem.endswith("_original"):
            continue
        cfg = load_config(config_path)
        assert 5000 in cfg["descriptors"]["n_sample_pairs"], config_path.name
        assert len(cfg["descriptors"]["seeds"]) >= 3, config_path.name
