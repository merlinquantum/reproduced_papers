"""Undertraining checks U1-U3: each config differs from the A0 config only where intended."""

from __future__ import annotations

import json

from common import PROJECT_DIR

CONFIGS = PROJECT_DIR / "configs"
INTENDED = {
    "e1_ks_check_long.json": {
        ("training", "epochs"): 100,
        ("training", "scheduler_step"): 40,
    },
    "e1_ks_check_unitary.json": {("loss", "lambda_unitary"): 1.0},
    "e1_ks_check_long_unitary.json": {
        ("training", "epochs"): 100,
        ("training", "scheduler_step"): 40,
        ("loss", "lambda_unitary"): 1.0,
    },
}


def _flatten(cfg: dict, prefix: tuple = ()) -> dict:
    flat = {}
    for key, value in cfg.items():
        if isinstance(value, dict):
            flat.update(_flatten(value, prefix + (key,)))
        else:
            flat[prefix + (key,)] = value
    return flat


def test_check_configs_change_only_the_intended_keys():
    base = _flatten(json.loads((CONFIGS / "e1_ks_classical.json").read_text()))
    for name, intended in INTENDED.items():
        check = _flatten(json.loads((CONFIGS / name).read_text()))
        changed = {
            key: check.get(key)
            for key in set(base) | set(check)
            if key != ("description",) and base.get(key) != check.get(key)
        }
        assert changed == intended, name
        assert check[("prior", "kind")] == "none", name


def test_check_sweep_plan_is_single_seed_and_uses_the_check_configs():
    plan = json.loads((CONFIGS / "sweeps" / "e1_check_stability.json").read_text())
    assert plan["seeds"] == [0]
    assert [c["config"] for c in plan["candidates"]] == [
        f"configs/{name}" for name in INTENDED
    ]
    assert all(c["args"] == ["--device", "mps"] for c in plan["candidates"])
