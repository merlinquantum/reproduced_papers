"""Selection rule of the sweep summariser, on synthetic metric files."""

import json

from cayley_unitary_adapters_llm.utils.summarize_sweep import summarize


def _sweep(tmp_path, values, tie_break):
    candidates = {}
    runs = []
    for name, (lr, value) in values.items():
        candidates[name] = {"name": name, "method": "m", "lr": lr, "seeds": [0]}
        run_dir = tmp_path / f"run_{name}"
        run_dir.mkdir()
        (run_dir / "metrics.json").write_text(json.dumps({"ppl": value}))
        runs.append(
            {
                "candidate": name,
                "seed": 0,
                "status": "COMPLETED",
                "metrics_path": f"run_{name}/metrics.json",
            }
        )
    rule = {
        "metric": "ppl",
        "direction": "minimize",
        "group_by": "method",
        "tie_tolerance": 0.005,
        "tie_break": tie_break,
    }
    spec = {"sweep_id": "t", "selection": rule, "candidates": list(candidates.values())}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    status = {
        "sweep_id": "t",
        "runs": runs,
        "spec_path": "spec.json",
        "selection_rule": rule,
    }
    (tmp_path / "sweep_status.json").write_text(json.dumps(status))
    return summarize(tmp_path)


def test_tie_prefers_paper_value_then_smaller_field(tmp_path):
    tie_break = {"field": "lr", "value": 1e-4, "fallback_min_field": "lr"}
    _, selected, complete = _sweep(
        tmp_path, {"a": (1e-3, 50.0), "b": (3e-3, 50.1), "c": (1e-2, 52.0)}, tie_break
    )
    assert complete and selected == ["a"]


def test_tie_with_paper_value_selects_it(tmp_path):
    tie_break = {"field": "lr", "value": 1e-4, "fallback_min_field": "lr"}
    _, selected, _ = _sweep(tmp_path, {"a": (1e-4, 50.2), "b": (1e-3, 50.0)}, tie_break)
    assert selected == ["a"]


def test_clear_winner_ignores_tie_break(tmp_path):
    tie_break = {"field": "lr", "value": 1e-4, "fallback_min_field": "lr"}
    _, selected, _ = _sweep(tmp_path, {"a": (1e-4, 53.0), "b": (1e-3, 50.0)}, tie_break)
    assert selected == ["b"]
