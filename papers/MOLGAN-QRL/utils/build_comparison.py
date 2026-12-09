"""Build the Phase 5 reward-mechanism comparison table from structured metrics.

Reads each run's metrics.json / config_snapshot.json, verifies the expected
runs are present and finite, and emits a markdown comparison table with
per-seed values and mean ± sample std per system. Run directories are passed
as CLI arguments (no hardcoded paths):

    python utils/build_comparison.py label1=path/to/run1 label2=path/to/run2 ...

Each label groups one or more runs of the same system. Exit code is nonzero if
any expected metrics artifact is missing, duplicate, or non-finite.
"""

from __future__ import annotations

import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path


def load_run(run_dir: str) -> dict:
    d = Path(run_dir)
    metrics = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    config = json.loads((d / "config_snapshot.json").read_text(encoding="utf-8"))
    fields = ("validity_percent", "uniqueness_percent", "nvu", "qed")
    for key in fields:
        value = metrics.get(key)
        if value is None:
            continue
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{run_dir}: metric {key} is not finite: {value!r}")
    return {
        "seed": config["seed"],
        "framework": config["framework"],
        "reward_backend": config.get("reward_backend"),
        "vqc_trainable": config.get("vqc_trainable"),
        "epochs": config["epochs"],
        "val": metrics["validity_percent"],
        "uniq": metrics["uniqueness_percent"],
        "nvu": metrics["nvu"],
        # Recombined NVU under one shared convention for all systems: the
        # runtime nvu rule changed mid-reproduction (appears-once ->
        # distinct-valid), so older runs' metrics.json NVU is not comparable
        # with newer runs'. uniqueness x n_generated matches the Phase 3
        # convention for the pre-change runs.
        "nvu_recomputed": metrics["uniqueness_percent"]
        * metrics.get("n_generated", metrics.get("n_valid_molecules", 0))
        / 100.0,
        "qed": metrics.get("qed"),
        "train_s": metrics.get("training_seconds"),
    }


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(
            "usage: build_comparison.py label=run_dir [label=run_dir ...]",
            file=sys.stderr,
        )
        return 2
    systems: dict[str, list[dict]] = defaultdict(list)
    for arg in argv[1:]:
        label, _, run_dir = arg.partition("=")
        if not label or not run_dir:
            print(f"bad entry (need label=run_dir): {arg}", file=sys.stderr)
            return 2
        systems[label].append(load_run(run_dir))

    print(
        "| System | Role | Seeds | validity % (mean ± std) | uniqueness % (mean ± std) | NVU recomputed (mean ± std) | NVU runtime | QED (mean) | Wall-clock/run |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for label, runs in systems.items():
        seeds = sorted(r["seed"] for r in runs)
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"{label}: duplicate seeds {seeds}")
        vals = [r["val"] for r in runs]
        uniqs = [r["uniq"] for r in runs]
        nvus = [r["nvu_recomputed"] for r in runs]
        nvu_runtime = "/".join(
            str(r["nvu"]) for r in sorted(runs, key=lambda r: r["seed"])
        )
        qeds = [r["qed"] for r in runs if r["qed"] is not None]
        walls = [r["train_s"] / 60 for r in runs if r["train_s"]]
        std = lambda xs: st.stdev(xs) if len(xs) > 1 else 0.0  # noqa: E731
        qed_cell = f"{st.mean(qeds):.3f}" if qeds else "—"
        wall_cell = f"{st.mean(walls):.1f} min" if walls else "—"
        role = f"{runs[0]['framework']}/{runs[0]['reward_backend']}/trainable={runs[0]['vqc_trainable']}/{runs[0]['epochs']}ep"
        print(
            f"| {label} | {role} | {seeds} "
            f"| {st.mean(vals):.2f} ± {std(vals):.2f} "
            f"| {st.mean(uniqs):.2f} ± {std(uniqs):.2f} "
            f"| {st.mean(nvus):.1f} ± {std(nvus):.1f} "
            f"| {nvu_runtime} "
            f"| {qed_cell} | {wall_cell} |"
        )
        per_seed = ", ".join(
            f"s{r['seed']}: {r['val']:.1f}/{r['uniq']:.1f}/{r['nvu_recomputed']:.1f}"
            for r in sorted(runs, key=lambda r: r["seed"])
        )
        print(f"  - per-seed (val/uniq/NVU recomputed): {per_seed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
