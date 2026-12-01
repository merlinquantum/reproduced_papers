"""Phase 05 fair comparison: photonic vs matched classical, controls and MerLin.

Usage::

    python utils/report_comparison.py --photonic <P5_final_photonic sweep> \
        --classical <P5_final_classical sweep> --frozen <P5_final_frozen sweep> \
        --merlin <P5_final_merlin sweep> --raw-floor <P5_final_raw_floor sweep> \
        --e8 <Phase 03 E8_metric_t09 sweep>

Reads only structured artifacts (``sweep_status.json``, ``metrics.json``,
``sweep_plan.json``) plus ``results/p5_lr_selection.json`` and the paper-reported
(stored-log) values in ``results/statistics.json``. Applies the decision rules frozen in
the Phase 5 Comparison Plan (``LOG.md``, 2026-11-24T15:30Z) and writes
``results/comparison.json`` (full precision) and ``results/comparison.md``.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
from pathlib import Path

import numpy as np
from plot_common import RESULTS_DIR, load_json, sweep_runs
from scipy import stats

ALPHA = 0.01
N_MODES = 6
PHOTONIC_PARAMETERS = 68
# Primary pairing (Phase 5 Comparison Plan): photonic n <-> classical with d = C(6, n).
MATCHED_DIMENSION = {n: math.comb(N_MODES, n) for n in range(1, 6)}
CLASSICAL_WIDTHS = {6: (3,), 15: (2,), 20: (1, 2)}


def collect(sweep_dir: Path, keys: tuple[str, ...]) -> dict[tuple, dict]:
    """Per-candidate run metrics with completeness and integrity checks."""
    plan = load_json(sweep_dir / "sweep_plan.json")
    expected: dict[tuple, int] = {}
    for run in plan["planned_runs"]:
        key = tuple(run["candidate"][k] for k in keys)
        expected[key] = expected.get(key, 0) + 1
    grouped: dict[tuple, dict] = {}
    for run in sweep_runs(sweep_dir):
        metrics = load_json(run["path"] / "metrics.json")
        # Read the split from the snapshot: Phase 03 runs predate ``evaluated_split``.
        split = load_json(run["path"] / "config_snapshot.json")["dataset"]["split"]
        if split != "authors":
            raise ValueError(
                f"{run['path']}: split {split!r}, expected the authors' split"
            )
        final = metrics["final"]
        values = {
            "test_loss": final["test_loss"],
            "test_pair_accuracy": final["test_pair_accuracy"],
            "test_nn_accuracy": final["test_nn_accuracy"],
            "wall_clock_seconds": metrics["wall_clock_seconds"],
        }
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError(f"non-finite metric in {run['path']}")
        key = tuple(run["candidate"][k] for k in keys)
        entry = grouped.setdefault(
            key,
            {
                "seeds": {},
                "lr": run["candidate"].get("training.lr"),
                "trainable_parameters": metrics["trainable_parameters"],
                "embedding_dimension": metrics["embedding_dimension"],
            },
        )
        if run["seed"] in entry["seeds"]:
            raise ValueError(f"duplicate seed {run['seed']} for {key}")
        entry["seeds"][run["seed"]] = values
    for key, entry in grouped.items():
        entry["expected_runs"] = expected[key]
        entry["successful_runs"] = len(entry["seeds"])
    for key in expected:
        grouped.setdefault(key, {"seeds": {}, "expected_runs": expected[key]})
    return grouped


def describe(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    out = {"n": int(array.size), "mean": float(array.mean())}
    if array.size > 1:
        half = (
            stats.t.ppf(0.975, array.size - 1)
            * array.std(ddof=1)
            / math.sqrt(array.size)
        )
        out |= {
            "std": float(array.std(ddof=1)),
            "ci95": [float(array.mean() - half), float(array.mean() + half)],
            "median": float(np.median(array)),
        }
    return out


def series(entry: dict, metric: str) -> list[float]:
    return [entry["seeds"][s][metric] for s in sorted(entry["seeds"])]


def compare(a: dict, b: dict, metric: str = "test_loss") -> dict:
    """Welch and Mann-Whitney tests of ``a`` against ``b`` (two-sided)."""
    x, y = series(a, metric), series(b, metric)
    return {
        "mean_difference": float(np.mean(x) - np.mean(y)),
        "relative_difference": float((np.mean(x) - np.mean(y)) / np.mean(y)),
        "welch_pvalue": float(stats.ttest_ind(x, y, equal_var=False).pvalue),
        "mannwhitney_pvalue": float(stats.mannwhitneyu(x, y).pvalue),
    }


def holm(pvalues: list[float]) -> list[float]:
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues))
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(pvalues) - rank) * pvalues[index])
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def verdict(comparison: dict, pvalue_key: str) -> str:
    if comparison[pvalue_key] >= ALPHA:
        return "not separated"
    return (
        "photonic lower loss"
        if comparison["mean_difference"] < 0
        else "classical lower loss"
    )


def system_row(name, role, provenance, scope, entry, matching, resources, status):
    row = {
        "system": name,
        "role": role,
        "provenance": provenance,
        "scope": scope,
        "successful_runs": entry.get("successful_runs", 0),
        "expected_runs": entry["expected_runs"],
        "lr": entry.get("lr"),
        "trainable_parameters": entry.get("trainable_parameters"),
        "embedding_dimension": entry.get("embedding_dimension"),
        "matching_basis": matching,
        "resources": resources,
        "status": status,
    }
    if entry.get("seeds"):
        for metric in (
            "test_loss",
            "test_pair_accuracy",
            "test_nn_accuracy",
            "wall_clock_seconds",
        ):
            row[metric] = describe(series(entry, metric))
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for flag in (
        "--photonic",
        "--classical",
        "--frozen",
        "--merlin",
        "--raw-floor",
        "--e8",
    ):
        parser.add_argument(flag, type=lambda p: Path(p).resolve(), required=True)
    args = parser.parse_args()

    photonic = collect(args.photonic, ("model.n_photons",))
    frozen = collect(args.frozen, ("model.n_photons",))
    merlin = collect(args.merlin, ("model.n_photons",))
    classical = collect(
        args.classical, ("model.embedding_dimension", "model.hidden_width")
    )
    raw_floor = next(iter(collect(args.raw_floor, ("model.kind",)).values()))
    e8 = collect(args.e8, ("model.n_photons",))
    selection = load_json(RESULTS_DIR / "p5_lr_selection.json")
    stored = {
        row["n_photons"]: row["stored"]
        for row in load_json(RESULTS_DIR / "statistics.json")["metric_learning"][
            "E8_released_code"
        ]["rows"]
        if row["threshold"] == 0.9
    }
    for family in (photonic, frozen, merlin, classical):
        for key, entry in family.items():
            if entry.get("successful_runs") != entry["expected_runs"]:
                raise ValueError(
                    f"incomplete candidate {key}: {entry.get('successful_runs')} / {entry['expected_runs']}"
                )

    # Stronger classical model at d = 20: lower mean test loss (rule fixed in the plan).
    def classical_for(dimension: int) -> tuple[int, int]:
        options = [(dimension, h) for h in CLASSICAL_WIDTHS[dimension]]
        return min(options, key=lambda k: np.mean(series(classical[k], "test_loss")))

    primary = []
    for n in range(1, 6):
        key = classical_for(MATCHED_DIMENSION[n])
        primary.append(
            {
                "n_photons": n,
                "classical": {"embedding_dimension": key[0], "hidden_width": key[1]},
                **compare(photonic[(n,)], classical[key]),
            }
        )
    for row, adjusted in zip(primary, holm([r["welch_pvalue"] for r in primary])):
        row["welch_pvalue_holm"] = adjusted
        row["verdict"] = verdict(row, "welch_pvalue_holm")

    secondary = {
        "photonic_vs_frozen": [
            {"n_photons": n, **compare(photonic[(n,)], frozen[(n,)])}
            for n in range(1, 6)
        ],
        "photonic_vs_n1": [
            {"n_photons": n, **compare(photonic[(n,)], photonic[(1,)])}
            for n in range(2, 6)
        ],
        "frozen_vs_n1": [
            {"n_photons": n, **compare(frozen[(n,)], frozen[(1,)])} for n in range(2, 6)
        ],
        "classical_vs_d6": [
            {
                "embedding_dimension": d,
                "hidden_width": h,
                **compare(classical[(d, h)], classical[(6, 3)]),
            }
            for (d, h) in sorted(classical)
            if d != 6
        ],
        "photonic_vs_raw_floor_mean_difference": {
            n: float(
                np.mean(series(photonic[(n,)], "test_loss"))
                - raw_floor["seeds"][0]["test_loss"]
            )
            for n in range(1, 6)
        },
    }
    for group in secondary.values():
        if isinstance(group, list):
            for row in group:
                row["separated"] = row["welch_pvalue"] < ALPHA

    merlin_equivalence = []
    for n in range(1, 6):
        differences = [
            abs(
                photonic[(n,)]["seeds"][s]["test_loss"]
                - merlin[(n,)]["seeds"][s]["test_loss"]
            )
            for s in photonic[(n,)]["seeds"]
        ]
        merlin_equivalence.append(
            {
                "n_photons": n,
                "max_abs_test_loss_difference": float(max(differences)),
                **compare(merlin[(n,)], photonic[(n,)]),
            }
        )

    e8_anchor = []
    for n in range(1, 6):
        if photonic[(n,)]["lr"] != 0.1:
            e8_anchor.append(
                {
                    "n_photons": n,
                    "applicable": False,
                    "selected_lr": photonic[(n,)]["lr"],
                }
            )
            continue
        differences = [
            abs(
                photonic[(n,)]["seeds"][s]["test_loss"]
                - e8[(n,)]["seeds"][s]["test_loss"]
            )
            for s in photonic[(n,)]["seeds"]
        ]
        e8_anchor.append(
            {
                "n_photons": n,
                "applicable": True,
                "max_abs_difference": float(max(differences)),
            }
        )

    # C5 against classical (rule fixed in the plan).
    wins = [r["n_photons"] for r in primary if r["verdict"] == "photonic lower loss"]
    losses = [r["n_photons"] for r in primary if r["verdict"] == "classical lower loss"]
    multi = [r for r in primary if r["n_photons"] >= 2]
    best_n = min(
        range(1, 6), key=lambda n: np.mean(series(photonic[(n,)], "test_loss"))
    )
    best_row = next(r for r in primary if r["n_photons"] == best_n)
    if all(r["verdict"] == "photonic lower loss" for r in multi):
        c5 = "SUPPORTED"
    elif any(r["verdict"] == "photonic lower loss" for r in multi):
        c5 = "PARTIALLY_SUPPORTED"
    elif (
        best_row["verdict"] in ("classical lower loss", "not separated")
        and not any(r["verdict"] == "photonic lower loss" for r in primary)
        and (losses or best_row["verdict"] == "not separated")
    ):
        c5 = "UNSUPPORTED"
    else:
        c5 = "UNRESOLVED"

    # C8: embedding dimension as the explanation of the photonic n trend.
    def relative_gain(entry, reference):
        return float(
            1
            - np.mean(series(entry, "test_loss"))
            / np.mean(series(reference, "test_loss"))
        )

    c8_pairs = []
    for n in (2, 3):
        key = classical_for(MATCHED_DIMENSION[n])
        classical_test = compare(classical[key], classical[(6, 3)])
        photonic_test = compare(photonic[(n,)], photonic[(1,)])
        c8_pairs.append(
            {
                "n_photons": n,
                "classical": {"embedding_dimension": key[0], "hidden_width": key[1]},
                "photonic_relative_gain_vs_n1": relative_gain(
                    photonic[(n,)], photonic[(1,)]
                ),
                "photonic_separated": photonic_test["welch_pvalue"] < ALPHA
                and photonic_test["mean_difference"] < 0,
                "classical_relative_gain_vs_d6": relative_gain(
                    classical[key], classical[(6, 3)]
                ),
                "classical_improves_separated": classical_test["welch_pvalue"] < ALPHA
                and classical_test["mean_difference"] < 0,
                # Plan wording: "no separated d dependence", in either direction.
                "classical_dependence_separated": classical_test["welch_pvalue"]
                < ALPHA,
                "classical_welch_pvalue": classical_test["welch_pvalue"],
            }
        )
    if all(
        p["classical_improves_separated"]
        and p["classical_relative_gain_vs_d6"] >= p["photonic_relative_gain_vs_n1"]
        for p in c8_pairs
    ):
        c8 = "UNSUPPORTED"
    elif all(not p["classical_dependence_separated"] for p in c8_pairs) and all(
        p["photonic_separated"] for p in c8_pairs
    ):
        c8 = "PARTIALLY_SUPPORTED"
    else:
        c8 = "UNRESOLVED"

    hardware = f"{platform.machine()} {platform.system()} (this Mac, 10 cores, CPU only), OMP_NUM_THREADS=1, 8 sweep workers"
    systems = []
    for n in range(1, 6):
        systems.append(
            system_row(
                f"photonic n = {n}",
                "reproduced paper method (tuned lr)",
                "local",
                "paper-accurate simulation, 100 seeds",
                photonic[(n,)],
                f"d = C(6, {n}) = {MATCHED_DIMENSION[n]}; 68 params",
                f"{n} photons, 6 modes, collision-free post-selection",
                "COMMENSURABLE",
            )
        )
    for d, h in sorted(classical):
        params = classical[(d, h)]["trainable_parameters"]
        systems.append(
            system_row(
                f"classical d = {d}, h = {h}",
                "additional fair baseline",
                "local",
                "100 seeds",
                classical[(d, h)],
                f"d = {d}; {params} params ({(params - PHOTONIC_PARAMETERS) / PHOTONIC_PARAMETERS:+.0%} vs 68)",
                "CPU MLP",
                "COMMENSURABLE",
            )
        )
    for n in range(1, 6):
        systems.append(
            system_row(
                f"frozen circuit n = {n}",
                "control (C8)",
                "local",
                "100 seeds",
                frozen[(n,)],
                f"d = {MATCHED_DIMENSION[n]}; 24 trained params",
                f"{n} photons, 6 modes",
                "COMMENSURABLE",
            )
        )
    for n in range(1, 6):
        systems.append(
            system_row(
                f"MerLin n = {n}",
                "photonic adaptation (Phase 04), not the reproduction",
                "local",
                "100 seeds, UNBUNCHED, exact probabilities",
                merlin[(n,)],
                f"as photonic n = {n}",
                f"MerLin QuantumLayer, {n} photons, 6 modes, threshold detection",
                "COMMENSURABLE",
            )
        )
    systems.append(
        system_row(
            "raw-feature floor",
            "control (no training)",
            "local",
            "deterministic, 1 run",
            raw_floor,
            "d = 12; 0 params",
            "none",
            "COMMENSURABLE",
        )
    )
    for n in range(1, 6):
        systems.append(
            {
                "system": f"paper stored logs n = {n}",
                "role": "paper-reported (authors' Fig. 4b logs)",
                "provenance": "paper",
                "scope": "authors' 100 seeds",
                "successful_runs": stored[n]["n_seeds"],
                "expected_runs": 100,
                "lr": 0.1,
                "trainable_parameters": PHOTONIC_PARAMETERS,
                "embedding_dimension": MATCHED_DIMENSION[n],
                "matching_basis": "none (paper compares photon numbers only)",
                "resources": f"{n} photons",
                "test_loss": stored[n],
                "status": "PARTIALLY_COMMENSURABLE: lr 0.1 untuned, plateau patience 30 / 500 epochs, n = 2, 4, 5 logs not regenerable (F8)",
            }
        )

    report = {
        "plan": "Phase 5 Comparison Plan, LOG.md 2026-11-24T15:30Z",
        "inputs": {k: str(v) for k, v in vars(args).items()},
        "hardware": hardware,
        "lr_selection": {
            family: [
                {k: v for k, v in row.items() if k != "std_validation_loss"}
                for row in rows
            ]
            for family, rows in selection["selection"].items()
        },
        "systems": systems,
        "primary_photonic_vs_matched_classical": primary,
        "secondary": secondary,
        "merlin_equivalence": merlin_equivalence,
        "e8_anchor": e8_anchor,
        "c8_dimension_test": c8_pairs,
        "outcomes": {
            "C5_vs_classical": c5,
            "C8_dimension": c8,
            "photonic_wins": wins,
            "classical_wins": losses,
            "best_photonic_n": best_n,
        },
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "comparison.json").write_text(json.dumps(report, indent=2))
    (RESULTS_DIR / "comparison.md").write_text(markdown(report))
    print(markdown(report))


def fmt(value: dict | None, digits: int = 5) -> str:
    if not value:
        return "-"
    if "std" in value:
        return f"{value['mean']:.{digits}f} +- {value['std']:.{digits}f}"
    return f"{value['mean']:.{digits}f}"


def markdown(report: dict) -> str:
    lines = [
        "# Phase 05 fair comparison (generated by utils/report_comparison.py)",
        "",
        f"Vowel metric learning, t = 0.9, authors' split (77 test samples), released-code Adam schedule with the selected lr; {report['hardware']}.",
        "",
        "| System | Role | Provenance | Scope | Runs ok / expected | lr | Params | d | Test loss (mean +- std) | Test pair acc. | Test 1-NN acc. | Wall clock per run (s) | Matching basis | Status |",
        "|---|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|",
    ]
    for s in report["systems"]:
        lines.append(
            f"| {s['system']} | {s['role']} | {s['provenance']} | {s['scope']} | {s['successful_runs']} / {s['expected_runs']} | {s['lr']} | "
            f"{s['trainable_parameters']} | {s['embedding_dimension']} | {fmt(s.get('test_loss'))} | {fmt(s.get('test_pair_accuracy'), 4)} | "
            f"{fmt(s.get('test_nn_accuracy'), 4)} | {fmt(s.get('wall_clock_seconds'), 2)} | {s['matching_basis']} | {s['status']} |"
        )
    lines += [
        "",
        "## Primary: photonic n vs matched classical (Welch, Holm over 5)",
        "",
        "| n | classical (d, h) | rel. diff (photonic vs classical) | Welch p | Holm p | Mann-Whitney p | verdict |",
        "|---:|---|---:|---:|---:|---:|---|",
    ]
    for r in report["primary_photonic_vs_matched_classical"]:
        c = r["classical"]
        lines.append(
            f"| {r['n_photons']} | ({c['embedding_dimension']}, {c['hidden_width']}) | {r['relative_difference']:+.1%} | "
            f"{r['welch_pvalue']:.2e} | {r['welch_pvalue_holm']:.2e} | {r['mannwhitney_pvalue']:.2e} | {r['verdict']} |"
        )
    lines += ["", "## Secondary comparisons (Welch, unadjusted, alpha 0.01)", ""]
    for name, rows in report["secondary"].items():
        if not isinstance(rows, list):
            continue
        lines.append(
            f"- {name}: "
            + "; ".join(
                f"{ {k: v for k, v in r.items() if k in ('n_photons', 'embedding_dimension', 'hidden_width')} } "
                f"rel {r['relative_difference']:+.1%}, p = {r['welch_pvalue']:.2e}"
                for r in rows
            )
        )
    lines += [
        "",
        "## MerLin adaptation vs photonic reproduction (same seeds and lr)",
        "",
        "; ".join(
            f"n = {r['n_photons']}: max |diff| {r['max_abs_test_loss_difference']:.1e}"
            for r in report["merlin_equivalence"]
        ),
        "",
        "## E8 anchor (photonic runs at lr 0.1 vs Phase 03 E8, same seeds)",
        "",
        "; ".join(
            f"n = {r['n_photons']}: "
            + (
                f"max |diff| {r['max_abs_difference']:.1e}"
                if r["applicable"]
                else f"n/a (selected lr {r['selected_lr']})"
            )
            for r in report["e8_anchor"]
        ),
        "",
        "## C8 dimension test",
        "",
    ]
    for p in report["c8_dimension_test"]:
        lines.append(
            f"- n = {p['n_photons']} vs n = 1: photonic gain {p['photonic_relative_gain_vs_n1']:+.1%} (separated {p['photonic_separated']}); "
            f"classical d = {p['classical']['embedding_dimension']} vs d = 6: gain {p['classical_relative_gain_vs_d6']:+.1%} (Welch p = {p['classical_welch_pvalue']:.1e}, d dependence separated {p['classical_dependence_separated']})"
        )
    o = report["outcomes"]
    lines += [
        "",
        f"**Outcomes (frozen rules):** C5 against classical: {o['C5_vs_classical']}; C8 dimension: {o['C8_dimension']}.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
