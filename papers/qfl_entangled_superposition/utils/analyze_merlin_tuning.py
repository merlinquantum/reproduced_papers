"""Analyse the `merlin_tuning` sweep with the selection rule declared in its plan.

For each scheme (eSQFL, Vanilla QFL, Vanilla SQNN; photonic adaptation):

1. rank candidates by mean validation L3 accuracy (seeds 0-4);
2. tie tolerance 0.01: among candidates within 0.01 of the best, select the one
   with the fewest knobs changed from the reference ``a2_lr0.01_encpi``, then
   smaller ``a``, then smaller ``lr``;
3. report test accuracy per depth, eSQFL fidelity and entropy for every candidate.

Then compare, on test and paired by seed: selected eSQFL vs selected Vanilla QFL
(L1, L3), selected eSQFL vs selected Vanilla SQNN (L3, entropy L2) and each
selected configuration vs its scheme reference (L3 accuracy, L1 fidelity).

Usage::

    python utils/analyze_merlin_tuning.py <merlin_tuning sweep dir> <out.json>
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate_sweep import get_metric, load_completed_runs  # noqa: E402

SCHEMES = ("esqfl", "vanilla_qfl", "vanilla_sqnn")
REFERENCE = {"a": 2.0, "lr": 0.01, "enc": "pi"}
TIE_TOLERANCE = 0.01
NAME_PATTERN = re.compile(
    r"^(?P<scheme>.+)_a(?P<a>[\d.]+)_lr(?P<lr>[\d.]+)_enc(?P<enc>\w+)$"
)


def knobs(name: str) -> dict:
    match = NAME_PATTERN.match(name)
    if match is None:
        raise ValueError(f"Unexpected candidate name {name}")
    return {
        "scheme": match["scheme"],
        "a": float(match["a"]),
        "lr": float(match["lr"]),
        "enc": match["enc"],
    }


def seed_values(runs: dict, candidate: str, path: str, seeds: list[int]) -> np.ndarray:
    return np.array([get_metric(runs[(candidate, seed)], path) for seed in seeds])


def paired(runs, a, b, path, seeds) -> dict:
    x, y = seed_values(runs, a, path, seeds), seed_values(runs, b, path, seeds)
    difference = x - y
    p_value = (
        float(stats.ttest_rel(x, y).pvalue) if np.ptp(difference) > 0 else float("nan")
    )
    return {
        "a": a,
        "b": b,
        "metric": path,
        "mean_a": float(x.mean()),
        "mean_b": float(y.mean()),
        "diff": float(difference.mean()),
        "p": p_value,
        "a_wins": int((difference > 0).sum()),
        "tie_within_0.01": bool(abs(difference.mean()) <= TIE_TOLERANCE),
    }


def select(table: list[dict]) -> tuple[dict, list[str]]:
    best = max(row["val_acc_L3"] for row in table)
    tied = [row for row in table if best - row["val_acc_L3"] <= TIE_TOLERANCE]

    def preference(row):
        changed = sum(row[k] != REFERENCE[k] for k in ("a", "lr", "enc"))
        return (changed, row["a"], row["lr"])

    return min(tied, key=preference), [row["candidate"] for row in tied]


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    sweep_dir, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    status, runs = load_completed_runs(sweep_dir)
    plan = json.loads((sweep_dir / "plan.json").read_text(encoding="utf-8"))
    seeds = plan["seeds"]
    expected = {(c["name"], s) for c in plan["candidates"] for s in seeds}
    missing = sorted(expected - set(runs))
    if missing:
        raise SystemExit(
            f"PARTIAL SWEEP: {len(missing)} missing runs, e.g. {missing[:3]}"
        )
    result = {"sweep_dir": str(sweep_dir), "schemes": {}, "comparisons": []}
    selected = {}
    for scheme in SCHEMES:
        table = []
        for name in plan["selection"]["groups"][scheme]:
            row = {"candidate": name, **knobs(name)}
            row["val_acc_L3"] = float(
                seed_values(runs, name, "final_validation.accuracy[-1]", seeds).mean()
            )
            for depth in range(3):
                values = seed_values(runs, name, f"final_test.accuracy[{depth}]", seeds)
                row[f"test_acc_L{depth + 1}"] = float(values.mean())
                row[f"test_acc_L{depth + 1}_std"] = float(values.std(ddof=1))
            for depth in range(2):
                row[f"test_fid_L{depth + 1}"] = float(
                    seed_values(
                        runs, name, f"final_test.fidelity_to_full[{depth}]", seeds
                    ).mean()
                )
            row["test_entropy_L2"] = float(
                seed_values(
                    runs, name, "final_test.entanglement_entropy[1]", seeds
                ).mean()
            )
            table.append(row)
        table.sort(key=lambda r: -r["val_acc_L3"])
        choice, tied = select(table)
        selected[scheme] = choice["candidate"]
        result["schemes"][scheme] = {
            "selected": choice["candidate"],
            "tied": tied,
            "table": table,
        }
        print(f"\n{scheme}: selected {choice['candidate']} (tied: {tied})")
        print("candidate | val L3 | test acc L1/L2/L3 (L3 sd) | fid L1/L2 | entropy L2")
        for row in table:
            print(
                f"{row['candidate']:34s} {row['val_acc_L3']:.3f} | "
                f"{row['test_acc_L1']:.3f}/{row['test_acc_L2']:.3f}/{row['test_acc_L3']:.3f}"
                f" ({row['test_acc_L3_std']:.3f}) | {row['test_fid_L1']:.3f}/{row['test_fid_L2']:.3f}"
                f" | {row['test_entropy_L2']:.3f}"
            )
    pairs = [
        (selected["esqfl"], selected["vanilla_qfl"], "final_test.accuracy[0]"),
        (selected["esqfl"], selected["vanilla_qfl"], "final_test.accuracy[-1]"),
        (selected["esqfl"], selected["vanilla_sqnn"], "final_test.accuracy[-1]"),
        (
            selected["esqfl"],
            selected["vanilla_sqnn"],
            "final_test.entanglement_entropy[1]",
        ),
    ]
    for scheme in SCHEMES:
        reference = f"{scheme}_a2_lr0.01_encpi"
        pairs.append((selected[scheme], reference, "final_test.accuracy[-1]"))
        pairs.append((selected[scheme], reference, "final_test.fidelity_to_full[0]"))
    print("\nPaired comparisons (test, seeds 0-4):")
    for a, b, path in pairs:
        if a == b:
            continue
        comparison = paired(runs, a, b, path, seeds)
        result["comparisons"].append(comparison)
        print(
            f"{a} vs {b} {path}: {comparison['diff']:+.3f} (p={comparison['p']:.2g},"
            f" {comparison['a_wins']}/{len(seeds)})"
        )
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nwritten {out_path}")


if __name__ == "__main__":
    main()
