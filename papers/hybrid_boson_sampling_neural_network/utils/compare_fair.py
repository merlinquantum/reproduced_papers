"""Phase 5: paired fair comparison of the photonic kernel with baselines B1-B4 and MerLin.

Usage (from the paper folder)::

    python utils/compare_fair.py --sweeps results/sweep_index.json

Applies the protocol frozen in LOG.md ("Phase 5 Comparison Plan - 2026-12-04T21:40:00Z"):

- every comparison is paired by repetition (same split, seed and, for kernel models,
  network initialisation); seeds are checked, not assumed;
- a pair of systems differs when ``|mean delta| > 2 SE(delta)`` of the per-seed
  differences, and ties otherwise;
- C1: photonic n = 5 (``tuned_c`` and C = 1) against tuned B1 (linear, RBF, sigmoid);
- C2: photonic n = 5 against B2 (tuned MLP) and B3 (Gaussian kernel on the same trained
  embedding), at C = 1 and at tuned C;
- C3: photonic against B4 (distinguishable photons) per n, plus the n = 5 minus n = 1
  gain of each kernel and the paired difference of the two gains.

The paper's own C = 1 baselines and the paper-reported Table I values are listed for
context; paper-reported values have no per-seed data and enter no paired test. MerLin
rows use the repetitions they have. No overall leader is selected.

Writes ``results/fair_comparison.json`` and ``results/fair_comparison.md``.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[i]) for i in (1, 3)]

from lib.reporting import (  # noqa: E402
    DATASET_LABELS,
    DATASETS,
    PAPER_TABLE1,
    RESULTS_DIR,
    load_sweep_index,
    scope_label,
    sweep_metrics,
    verify_sweep,
)

TOP_N = 5
# Kernel metrics: C = 1 is the paper's protocol, tuned_c is C chosen by 5-fold CV.
KERNEL_METRICS = {"C=1": ("test_accuracy",), "tuned C": ("tuned_c", "test_accuracy")}
B1_NAMES = ("tuned_linear", "tuned_rbf", "tuned_sigmoid")
PAPER_BASELINES = ("paper_linear", "paper_sigmoid", "paper_nn")


def _value(record: dict, path: tuple[str, ...]) -> float:
    for part in path:
        record = record[part]
    return 100.0 * float(record)


def paired_test(ours: dict, theirs: dict) -> dict:
    """Apply the frozen paired 2-SE rule to two {repetition: (seed, accuracy %)} maps.

    Parameters
    ----------
    ours, theirs : dict
        Repetition to ``(seed, accuracy in %)``. Both must hold the same repetitions
        with the same seeds.

    Returns
    -------
    dict
        Means, sample stds, per-seed deltas (ours minus theirs), mean delta, SE and the
        verdict ``"higher"``, ``"lower"`` or ``"tie"`` (for ``ours``).

    Raises
    ------
    ValueError
        If the repetitions or seeds differ, or fewer than two pairs exist.
    """
    if sorted(ours) != sorted(theirs):
        raise ValueError(f"Repetitions differ: {sorted(ours)} vs {sorted(theirs)}")
    repetitions = sorted(ours)
    for repetition in repetitions:
        if ours[repetition][0] != theirs[repetition][0]:
            raise ValueError(
                f"Seed mismatch at repetition {repetition}: "
                f"{ours[repetition][0]} vs {theirs[repetition][0]}"
            )
    if len(repetitions) < 2:
        raise ValueError("The paired rule needs at least two repetitions")
    a = np.array([ours[r][1] for r in repetitions])
    b = np.array([theirs[r][1] for r in repetitions])
    delta = a - b
    mean_delta = float(delta.mean())
    standard_error = float(delta.std(ddof=1) / math.sqrt(len(delta)))
    if abs(mean_delta) > 2 * standard_error:
        verdict = "higher" if mean_delta > 0 else "lower"
    else:
        verdict = "tie"
    return {
        "repetitions": repetitions,
        "seeds": [ours[r][0] for r in repetitions],
        "ours_mean": float(a.mean()),
        "ours_std": float(a.std(ddof=1)),
        "theirs_mean": float(b.mean()),
        "theirs_std": float(b.std(ddof=1)),
        "ours_values": a.tolist(),
        "theirs_values": b.tolist(),
        "delta_values": delta.tolist(),
        "mean_delta": mean_delta,
        "se_delta": standard_error,
        "verdict": verdict,
    }


def kernel_series(records: list[dict], n_photons: int, path) -> dict:
    """{repetition: (seed, accuracy %)} for one photon number of a kernel sweep."""
    return {
        r["repetition"]: (r["seed"], _value(r, path))
        for r in records
        if r["n_photons"] == n_photons
    }


def classical_series(records: list[dict], name: str) -> dict:
    """{repetition: (seed, accuracy %)} for one classical baseline."""
    return {
        r["repetition"]: (r["seed"], _value(r, (name, "test_accuracy")))
        for r in records
    }


def _mean(values) -> float:
    return float(np.mean(list(values)))


def _system(
    name, role, provenance, sweep, scope, coverage, matching, params, seconds, status
):
    return {
        "system": name,
        "role": role,
        "provenance": provenance,
        "sweep": sweep,
        "scope": scope,
        "runs": coverage,
        "metric": "test accuracy (%), higher is better",
        "variability": "sample std over repetitions; paired SE of per-seed deltas",
        "matching": matching,
        "trainable_params": params,
        "seconds_per_run": seconds,
        "status": status,
    }


def _coverage(sweep_dir: Path) -> tuple[str, bool]:
    check = verify_sweep(sweep_dir)
    label = "COMPLETE" if check["complete"] else "PARTIAL"
    return f"{label} {check['observed']}/{check['expected']}", check["complete"]


def dataset_block(dataset: str, index: dict) -> dict:
    """Systems, paired comparisons and the C3 gain test for one dataset."""
    roles = {
        "photonic": f"table1_{dataset}_original",
        "classical": f"table1_{dataset}_classical",
        "B3": f"control_{dataset}_gaussian",
        "B4": f"control_{dataset}_distinguishable",
        "merlin": f"merlin_{dataset}",
    }
    records, systems, missing = {}, [], []
    for key, role in roles.items():
        if role not in index:
            if key != "merlin":
                missing.append(role)
            continue
        coverage, complete = _coverage(index[role])
        if not complete:
            missing.append(f"{role} ({coverage})")
            continue
        records[key] = (sweep_metrics(index[role])["records"], role, coverage)

    block = {"dataset": dataset, "missing_evidence": missing, "systems": [], "rows": []}
    if "photonic" not in records or "classical" not in records:
        return block

    photonic, photonic_role, photonic_cov = records["photonic"]
    classical, classical_role, classical_cov = records["classical"]
    top = [r for r in photonic if r["n_photons"] == TOP_N]
    embedding_params = top[0]["d_raw"] * top[0]["d_circuit"] + top[0]["d_circuit"]
    rel = lambda role: str(Path(index[role]).relative_to(index[role].parents[1]))  # noqa: E731

    systems.append(
        _system(
            f"Photonic kernel n = {TOP_N}",
            "method (reproduced)",
            "local run (rp-2)",
            rel(photonic_role),
            scope_label(index[photonic_role]),
            photonic_cov,
            "reference",
            embedding_params,
            _mean(r["seconds"] for r in top),
            "reference",
        )
    )
    for name in PAPER_BASELINES + B1_NAMES + ("tuned_nn",):
        first = classical[0][name]
        if "trainable_params" in first:
            params = first["trainable_params"]
        else:
            params = 0
        if name.startswith("paper"):
            role, matching = (
                "paper baseline (reproduced)",
                "paper protocol (C = 1, untuned)",
            )
        elif name == "tuned_nn":
            role = "B2"
            matching = "same NN architecture as the paper; lr grid, early stopping"
        else:
            role = "B1"
            matching = f"same data; {first['n_candidates']} CV configurations"
        systems.append(
            _system(
                name,
                role,
                "local run (rp-2)",
                rel(classical_role),
                scope_label(index[classical_role]),
                classical_cov,
                matching,
                params,
                _mean(r[name]["seconds"] for r in classical),
                "COMMENSURABLE",
            )
        )
    for key, label, matching in (
        (
            "B3",
            "Gaussian kernel on trained embedding",
            "same network, loss, 50 steps, SVM protocol",
        ),
        (
            "B4",
            "Distinguishable-photon kernel n = 1..5",
            "same circuit, network, loss, 50 steps, n",
        ),
    ):
        if key in records:
            rows, role, cov = records[key]
            systems.append(
                _system(
                    label,
                    key,
                    "local run (rp-2)",
                    rel(role),
                    scope_label(index[role]),
                    cov,
                    matching,
                    embedding_params,
                    _mean(r["seconds"] for r in rows),
                    "COMMENSURABLE",
                )
            )
    if "merlin" in records:
        rows, role, cov = records["merlin"]
        n_values = sorted({r["n_photons"] for r in rows})
        repetitions = sorted({r["repetition"] for r in rows})
        systems.append(
            _system(
                f"MerLin FidelityKernel n = {n_values}",
                "MerLin adaptation (Phase 4)",
                "local run (rp-2)",
                rel(role),
                scope_label(index[role]),
                cov,
                f"same network, loss, SVM protocol; repetitions {repetitions}",
                embedding_params,
                _mean(r["seconds"] for r in rows),
                "COMMENSURABLE" if len(repetitions) == 5 else "PARTIALLY_COMMENSURABLE",
            )
        )
    paper = PAPER_TABLE1[dataset]
    systems.append(
        _system(
            "Paper Table I",
            "paper-reported",
            "paper (arXiv:2510.13332v2)",
            None,
            "paper-reported",
            "single values, no seeds",
            "not paired",
            None,
            None,
            "INCOMPARABLE (no per-seed values; context only)",
        )
    )
    block["paper_table1"] = paper
    block["systems"] = systems

    def add(claim, ours_label, ours, theirs_label, theirs, metric):
        result = paired_test(ours, theirs)
        block["rows"].append(
            {
                "claim": claim,
                "metric": metric,
                "ours": ours_label,
                "theirs": theirs_label,
            }
            | result
        )

    for metric, path in KERNEL_METRICS.items():
        ours = kernel_series(photonic, TOP_N, path)
        for name in B1_NAMES:
            add(
                "C1",
                f"photonic n={TOP_N}",
                ours,
                name,
                classical_series(classical, name),
                metric,
            )
        if metric == "C=1":
            for name in ("paper_linear", "paper_sigmoid"):
                add(
                    "paper",
                    f"photonic n={TOP_N}",
                    ours,
                    name,
                    classical_series(classical, name),
                    metric,
                )
            add(
                "paper",
                f"photonic n={TOP_N}",
                ours,
                "paper_nn",
                classical_series(classical, "paper_nn"),
                metric,
            )
        add(
            "C2",
            f"photonic n={TOP_N}",
            ours,
            "B2 tuned_nn",
            classical_series(classical, "tuned_nn"),
            metric,
        )
        if "B3" in records:
            gaussian = kernel_series(records["B3"][0], 1, path)
            add("C2", f"photonic n={TOP_N}", ours, "B3 gaussian", gaussian, metric)
        if "B4" in records:
            distinguishable = records["B4"][0]
            for n in range(1, TOP_N + 1):
                add(
                    "C3",
                    f"photonic n={n}",
                    kernel_series(photonic, n, path),
                    f"B4 n={n}",
                    kernel_series(distinguishable, n, path),
                    metric,
                )
            gains = {}
            for label, rows in (("photonic", photonic), ("B4", distinguishable)):
                high = kernel_series(rows, TOP_N, path)
                low = kernel_series(rows, 1, path)
                add("C3 gain", f"{label} n={TOP_N}", high, f"{label} n=1", low, metric)
                gains[label] = {
                    r: (high[r][0], high[r][1] - low[r][1]) for r in sorted(high)
                }
            add(
                "C3 gain diff",
                "photonic gain (n5-n1)",
                gains["photonic"],
                "B4 gain (n5-n1)",
                gains["B4"],
                metric,
            )
        if "merlin" in records:
            merlin = records["merlin"][0]
            n_merlin = max(r["n_photons"] for r in merlin)
            merlin_series = kernel_series(merlin, n_merlin, path)
            reps = sorted(merlin_series)
            for name in B1_NAMES:
                base = classical_series(classical, name)
                add(
                    "MerLin",
                    f"MerLin n={n_merlin}",
                    merlin_series,
                    name,
                    {r: base[r] for r in reps},
                    metric,
                )
            base = classical_series(classical, "tuned_nn")
            add(
                "MerLin",
                f"MerLin n={n_merlin}",
                merlin_series,
                "B2 tuned_nn",
                {r: base[r] for r in reps},
                metric,
            )
    if "B4" in records:
        sanity = [
            abs(a - b)
            for metric_path in KERNEL_METRICS.values()
            for a, b in zip(
                (
                    v[1]
                    for _, v in sorted(kernel_series(photonic, 1, metric_path).items())
                ),
                (
                    v[1]
                    for _, v in sorted(
                        kernel_series(records["B4"][0], 1, metric_path).items()
                    )
                ),
            )
        ]
        block["b4_n1_sanity_max_abs_diff_pp"] = float(max(sanity))
    return block


def _fmt(value, digits=2):
    return "-" if value is None else f"{value:.{digits}f}"


def markdown(report: dict) -> str:
    lines = [
        "# Phase 5: fair paired comparison",
        "",
        "Protocol: LOG.md, Phase 5 Comparison Plan (2026-12-04T21:40:00Z). Test accuracy in %, "
        "mean ± sample std over the paired repetitions; Δ = first system − second, same "
        "split and seed. Verdict for the first system: **higher** or **lower** when "
        "|mean Δ| > 2 SE(Δ), otherwise **tie**. No overall leader is selected.",
    ]
    for block in report["datasets"]:
        label = DATASET_LABELS[block["dataset"]]
        lines += ["", f"## {label}", ""]
        if block["missing_evidence"]:
            lines += [f"EVIDENCE_MISSING: {', '.join(block['missing_evidence'])}", ""]
        if block["systems"]:
            lines += [
                "| system | role | provenance | scope | runs | params | s/run | matching | status |",
                "|---|---|---|---|---|---|---|---|---|",
            ]
            for s in block["systems"]:
                lines.append(
                    f"| {s['system']} | {s['role']} | {s['provenance']} | {s['scope']} | "
                    f"{s['runs']} | {s['trainable_params'] if s['trainable_params'] is not None else '-'} | "
                    f"{_fmt(s['seconds_per_run'], 1)} | {s['matching']} | {s['status']} |"
                )
            paper = block["paper_table1"]
            lines += [
                "",
                "Paper-reported Table I (context only): "
                + ", ".join(f"{k} {v:.2f}" for k, v in paper.items()),
            ]
        if "b4_n1_sanity_max_abs_diff_pp" in block:
            lines.append(
                "B4 sanity check, n = 1 equals the photonic kernel: max |Δ| = "
                f"{block['b4_n1_sanity_max_abs_diff_pp']:.2e} pp"
            )
        if block["rows"]:
            lines += [
                "",
                "| claim | metric | first | second | first acc | second acc | mean Δ | SE | 2 SE | verdict |",
                "|---|---|---|---|---|---|---|---|---|---|",
            ]
            for row in block["rows"]:
                lines.append(
                    f"| {row['claim']} | {row['metric']} | {row['ours']} | {row['theirs']} | "
                    f"{row['ours_mean']:.2f} ± {row['ours_std']:.2f} | "
                    f"{row['theirs_mean']:.2f} ± {row['theirs_std']:.2f} | "
                    f"{row['mean_delta']:+.2f} | {row['se_delta']:.2f} | "
                    f"{2 * row['se_delta']:.2f} | {row['verdict']} |"
                )
    lines += [
        "",
        "## Verdict counts per claim",
        "",
        "| claim | metric | higher | tie | lower |",
        "|---|---|---|---|---|",
    ]
    for (claim, metric), counts in report["verdict_counts"].items():
        lines.append(
            f"| {claim} | {metric} | {counts['higher']} | {counts['tie']} | {counts['lower']} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    index = load_sweep_index(argv, __doc__.splitlines()[0])
    blocks = [dataset_block(dataset, index) for dataset in DATASETS]
    counts: dict = {}
    for block in blocks:
        for row in block["rows"]:
            key = (row["claim"], row["metric"])
            counts.setdefault(key, {"higher": 0, "tie": 0, "lower": 0})[
                row["verdict"]
            ] += 1
    report = {
        "protocol": "LOG.md Phase 5 Comparison Plan 2026-12-04T21:40:00Z",
        "rule": "difference when |mean delta| > 2 SE of paired per-seed deltas, else tie",
        "datasets": blocks,
        "verdict_counts": counts,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    serialisable = dict(report)
    serialisable["verdict_counts"] = [
        {"claim": c, "metric": m} | v for (c, m), v in counts.items()
    ]
    (RESULTS_DIR / "fair_comparison.json").write_text(
        json.dumps(serialisable, indent=2), encoding="utf-8"
    )
    (RESULTS_DIR / "fair_comparison.md").write_text(markdown(report), encoding="utf-8")
    print(RESULTS_DIR / "fair_comparison.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
