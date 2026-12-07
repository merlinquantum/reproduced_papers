"""Phase 4: paired comparison of the MerLin kernel with the Phase 3 permanent kernel.

Usage (from the paper folder)::

    python utils/compare_merlin.py --sweeps results/sweep_index.json

Pairs every MerLin run with the Phase 3 run of the same dataset, photon number and
repetition (same split, seed and network initialisation) and applies the rule
predeclared in LOG.md (Phase 4 Adaptation Plan): the adaptation preserves the
original behaviour at a grid point when ``|mean delta| <= 1`` percentage point
and ``|mean delta| <= 2 SE`` of the paired differences. Also reports the MerLin
noise-extension table and per-run wall-clock. Writes
``results/merlin_comparison.json`` and ``results/merlin_comparison.md``.

Index roles: ``merlin_ionosphere`` (paired with ``table1_ionosphere_original``) and
``merlin_mnist`` (paired with ``table1_mnist_original``); a missing role is skipped.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[i]) for i in (1, 3)]

from lib.reporting import (  # noqa: E402
    RESULTS_DIR,
    load_sweep_index,
    scope_label,
    sweep_metrics,
    verify_sweep,
)

PAIRS = (
    ("merlin_ionosphere", "table1_ionosphere_original"),
    ("merlin_mnist", "table1_mnist_original"),
)
TOLERANCE_PP = 1.0


def _records_by_key(sweep_dir: Path) -> dict[tuple[int, int], dict]:
    return {
        (record["n_photons"], record["repetition"]): record
        for record in sweep_metrics(sweep_dir)["records"]
    }


def paired_rows(merlin_dir: Path, reference_dir: Path) -> list[dict]:
    """One row per photon number with the paired accuracy differences."""
    merlin, reference = _records_by_key(merlin_dir), _records_by_key(reference_dir)
    rows = []
    for n_photons in sorted({key[0] for key in merlin}):
        keys = sorted(key for key in merlin if key[0] == n_photons)
        missing = [key for key in keys if key not in reference]
        if missing:
            raise KeyError(f"No Phase 3 run for {missing} in {reference_dir}")
        row = {"n_photons": n_photons, "repetitions": [key[1] for key in keys]}
        for metric, path in (
            ("test_accuracy", ("test_accuracy",)),
            ("tuned_c_test_accuracy", ("tuned_c", "test_accuracy")),
        ):
            pairs = []
            for key in keys:
                values = []
                for record in (merlin[key], reference[key]):
                    value = record
                    for part in path:
                        value = value.get(part) if isinstance(value, dict) else None
                    values.append(value)
                if None not in values:
                    pairs.append(values)
            if not pairs:
                continue
            ours = 100 * np.array([pair[0] for pair in pairs])
            base = 100 * np.array([pair[1] for pair in pairs])
            delta = ours - base
            standard_error = (
                float(delta.std(ddof=1) / math.sqrt(len(delta)))
                if len(delta) > 1
                else None
            )
            mean_delta = float(delta.mean())
            within_se = standard_error is None or abs(mean_delta) <= 2 * standard_error
            if standard_error == 0.0:
                within_se = mean_delta == 0.0
            row[metric] = {
                "merlin_mean": float(ours.mean()),
                "merlin_std": float(ours.std(ddof=1)) if len(ours) > 1 else None,
                "phase3_mean": float(base.mean()),
                "phase3_std": float(base.std(ddof=1)) if len(base) > 1 else None,
                "delta_values": delta.tolist(),
                "mean_delta": mean_delta,
                "se_delta": standard_error,
                "max_abs_delta": float(np.abs(delta).max()),
                "n_identical": int((delta == 0).sum()),
                "preserved": bool(abs(mean_delta) <= TOLERANCE_PP and within_se),
            }
        row["merlin_seconds_mean"] = float(
            np.mean([merlin[key]["seconds"] for key in keys])
        )
        row["phase3_seconds_mean"] = float(
            np.mean([reference[key]["seconds"] for key in keys])
        )
        rows.append(row)
    return rows


def noise_rows(merlin_dir: Path) -> list[dict]:
    """Mean and std over repetitions of every evaluation-only noise setting."""
    records = sweep_metrics(merlin_dir)["records"]
    names = list(records[0].get("merlin_noise_eval", {}))
    rows = []
    for name in names:
        entries = [record["merlin_noise_eval"][name] for record in records]
        accuracies = 100 * np.array([entry["test_accuracy"] for entry in entries])
        rows.append(
            {
                "setting": name,
                "noise": entries[0]["noise"],
                "test_accuracy_mean": float(accuracies.mean()),
                "test_accuracy_std": float(accuracies.std(ddof=1))
                if len(accuracies) > 1
                else None,
                "test_accuracy_values": accuracies.tolist(),
                "diagonal_mean": float(np.mean([e["diagonal_mean"] for e in entries])),
                "off_diagonal_mean": float(
                    np.mean([e["off_diagonal_mean"] for e in entries])
                ),
                "seconds_mean": float(np.mean([e["seconds"] for e in entries])),
            }
        )
    return rows


def _fmt(value, digits=2):
    return "-" if value is None else f"{value:.{digits}f}"


def markdown(report: dict) -> str:
    lines = [
        "# Phase 4: MerLin kernel vs Phase 3 permanent kernel (paired)",
        "",
        "Rule (LOG.md, Phase 4 Adaptation Plan): preserved when |mean Δ| ≤ "
        f"{TOLERANCE_PP} pp and |mean Δ| ≤ 2 SE. Accuracies in %; Δ = MerLin − Phase 3, "
        "same split, seed and initialisation.",
    ]
    for role, block in report["comparisons"].items():
        lines += [
            "",
            f"## {role} (scope {block['scope']}; {block['coverage']})",
            "",
            "| n | reps | MerLin | Phase 3 | mean Δ | SE | max abs Δ | identical | "
            "preserved | tuned-C mean Δ | s/run MerLin | s/run Phase 3 |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for row in block["rows"]:
            acc, tuned = row["test_accuracy"], row.get("tuned_c_test_accuracy", {})
            lines.append(
                f"| {row['n_photons']} | {len(row['repetitions'])} | "
                f"{_fmt(acc['merlin_mean'])} ± {_fmt(acc['merlin_std'])} | "
                f"{_fmt(acc['phase3_mean'])} ± {_fmt(acc['phase3_std'])} | "
                f"{acc['mean_delta']:+.3f} | {_fmt(acc['se_delta'], 3)} | "
                f"{acc['max_abs_delta']:.3f} | {acc['n_identical']}/"
                f"{len(row['repetitions'])} | {'yes' if acc['preserved'] else 'NO'} | "
                f"{_fmt(tuned.get('mean_delta'), 3)} | "
                f"{row['merlin_seconds_mean']:.0f} | {row['phase3_seconds_mean']:.0f} |"
            )
        if block.get("noise"):
            lines += [
                "",
                "### Evaluation-only MerLin noise (frozen networks, new SVM, C = 1)",
                "",
                "| setting | noise | test accuracy | K_ii mean | K_ij mean (i≠j) | s |",
                "|---|---|---|---|---|---|",
            ]
            for row in block["noise"]:
                lines.append(
                    f"| {row['setting']} | {row['noise'] or 'none'} | "
                    f"{row['test_accuracy_mean']:.2f} ± "
                    f"{_fmt(row['test_accuracy_std'])} | {row['diagonal_mean']:.4f} | "
                    f"{row['off_diagonal_mean']:.4f} | {row['seconds_mean']:.0f} |"
                )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    index = load_sweep_index(argv, __doc__.splitlines()[0])
    report = {"tolerance_pp": TOLERANCE_PP, "comparisons": {}}
    for role, reference_role in PAIRS:
        if role not in index:
            continue
        coverage = verify_sweep(index[role])
        block = {
            "sweep": str(index[role]),
            "reference_sweep": str(index[reference_role]),
            "scope": scope_label(index[role]),
            "coverage": (
                f"{'COMPLETE' if coverage['complete'] else 'PARTIAL'} SWEEP "
                f"{coverage['observed']}/{coverage['expected']}"
            ),
            "rows": paired_rows(index[role], index[reference_role]),
        }
        noise = noise_rows(index[role])
        if noise:
            block["noise"] = noise
        report["comparisons"][role] = block
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "merlin_comparison.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    text = markdown(report)
    (RESULTS_DIR / "merlin_comparison.md").write_text(text, encoding="utf-8")
    print(RESULTS_DIR / "merlin_comparison.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
