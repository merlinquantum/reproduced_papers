"""Phase 04 statistics: MerLin port check and distinguishability study.

Usage::

    python utils/report_merlin.py --port <P4_merlin_t09 sweep> --original <E8b sweep> \
        --noise <P4_merlin_indistinguishability sweep> \
        --control <P4_merlin_distinguishable_control sweep>

Writes ``results/merlin_statistics.json`` (full precision) and
``results/merlin_statistics.md``. Applies the rules fixed in the Phase 4 Adaptation
Plan and its amendment (``LOG.md``):

* port preserved for n when KS and Welch p >= 0.01 against the original sweep, and
  every seed's epoch-0 test loss agrees to 1e-9;
* the advantage over n = 1 persists at a level when mean loss(n) < mean loss(n = 1)
  with Welch p < 0.01.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from plot_common import RESULTS_DIR, load_json, padded, sweep_runs
from scipy import stats

HORIZON = 300


def per_run(sweep_dir: Path, keys: tuple[str, ...]) -> dict[tuple, list[dict]]:
    grouped = defaultdict(list)
    for run in sweep_runs(sweep_dir):
        curves = np.load(run["path"] / "curves.npz")
        metrics = load_json(run["path"] / "metrics.json")
        grouped[tuple(run["candidate"][k] for k in keys)].append(
            {
                "seed": run["seed"],
                "initial_test_loss": float(curves["test_loss"][0]),
                "horizon_test_loss": float(padded(curves["test_loss"], HORIZON)[-1]),
                "test_pair_accuracy": metrics["final"]["test_pair_accuracy"],
                "test_nn_accuracy": metrics["final"]["test_nn_accuracy"],
                "wall_clock_seconds": metrics["wall_clock_seconds"],
            }
        )
    return grouped


def describe(values: list[float]) -> dict[str, float]:
    array = np.asarray(values)
    half = stats.t.ppf(0.975, array.size - 1) * array.std(ddof=1) / np.sqrt(array.size)
    return {
        "n": int(array.size),
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)),
        "ci95": [float(array.mean() - half), float(array.mean() + half)],
    }


def port_table(port_dir: Path, original_dir: Path) -> list[dict]:
    merlin = per_run(port_dir, ("model.n_photons",))
    original = per_run(original_dir, ("model.n_photons",))
    rows = []
    for (n_photons,), runs in sorted(merlin.items()):
        by_seed = {r["seed"]: r for r in original[(n_photons,)]}
        initial_gap = max(
            abs(r["initial_test_loss"] - by_seed[r["seed"]]["initial_test_loss"])
            for r in runs
        )
        a = [r["horizon_test_loss"] for r in runs]
        b = [by_seed[r["seed"]]["horizon_test_loss"] for r in runs]
        ks = float(stats.ks_2samp(a, b).pvalue)
        welch = float(stats.ttest_ind(a, b, equal_var=False).pvalue)
        rows.append(
            {
                "n_photons": n_photons,
                "merlin": describe(a),
                "original": describe(b),
                "max_initial_test_loss_difference": initial_gap,
                "ks_pvalue": ks,
                "welch_pvalue": welch,
                "preserved": bool(initial_gap < 1e-9 and ks >= 0.01 and welch >= 0.01),
                "merlin_mean_wall_clock_seconds": float(
                    np.mean([r["wall_clock_seconds"] for r in runs])
                ),
                "original_mean_wall_clock_seconds": float(
                    np.mean([by_seed[r["seed"]]["wall_clock_seconds"] for r in runs])
                ),
            }
        )
    return rows


def noise_table(noise_dirs: list[Path]) -> list[dict]:
    runs: dict[tuple, list[dict]] = {}
    for sweep in noise_dirs:
        runs.update(per_run(sweep, ("model.indistinguishability", "model.n_photons")))
    rows = []
    for level in sorted({lv for lv, _ in runs}, reverse=True):
        baseline = [r["horizon_test_loss"] for r in runs[(level, 1)]]
        for n_photons in sorted({n for _, n in runs}):
            values = [r["horizon_test_loss"] for r in runs[(level, n_photons)]]
            ideal = [r["horizon_test_loss"] for r in runs[(1.0, n_photons)]]
            row = {
                "indistinguishability": level,
                "n_photons": n_photons,
                "test_loss": describe(values),
                "test_pair_accuracy": describe(
                    [r["test_pair_accuracy"] for r in runs[(level, n_photons)]]
                ),
                "welch_pvalue_vs_ideal_same_n": float(
                    stats.ttest_ind(values, ideal, equal_var=False).pvalue
                ),
                "mean_wall_clock_seconds": float(
                    np.mean([r["wall_clock_seconds"] for r in runs[(level, n_photons)]])
                ),
            }
            if n_photons > 1:
                pvalue = float(
                    stats.ttest_ind(values, baseline, equal_var=False).pvalue
                )
                row["welch_pvalue_vs_n1"] = pvalue
                row["advantage_persists"] = bool(
                    np.mean(values) < np.mean(baseline) and pvalue < 0.01
                )
            rows.append(row)
    return rows


def markdown(report: dict) -> str:
    lines = [
        "# Phase 04 statistics (generated by utils/report_merlin.py)",
        "",
        "## MerLin port vs original simulator (Fig. 4b protocol, 100 seeds)",
        "",
        "| n | MerLin mean +- std | Original mean +- std | max epoch-0 diff | KS p | Welch p | preserved | mean wall clock MerLin / original (s) |",
        "|---:|---|---|---:|---:|---:|---|---|",
    ]
    for r in report["port"]:
        lines.append(
            f"| {r['n_photons']} | {r['merlin']['mean']:.5f} +- {r['merlin']['std']:.5f} | "
            f"{r['original']['mean']:.5f} +- {r['original']['std']:.5f} | "
            f"{r['max_initial_test_loss_difference']:.1e} | {r['ks_pvalue']:.3f} | "
            f"{r['welch_pvalue']:.3f} | {r['preserved']} | "
            f"{r['merlin_mean_wall_clock_seconds']:.2f} / {r['original_mean_wall_clock_seconds']:.2f} |"
        )
    lines += [
        "",
        "## Distinguishability study (FOCK + n-photon post-selection, 20 seeds)",
        "",
        "| indistinguishability | n | test loss mean +- std | pair accuracy | Welch p vs n = 1 | advantage persists | Welch p vs ideal (same n) |",
        "|---:|---:|---|---:|---:|---|---:|",
    ]
    for r in report["noise"]:
        vs_n1 = f"{r['welch_pvalue_vs_n1']:.1e}" if "welch_pvalue_vs_n1" in r else ""
        persists = r.get("advantage_persists", "")
        lines.append(
            f"| {r['indistinguishability']} | {r['n_photons']} | "
            f"{r['test_loss']['mean']:.5f} +- {r['test_loss']['std']:.5f} | "
            f"{r['test_pair_accuracy']['mean']:.4f} | {vs_n1} | {persists} | "
            f"{r['welch_pvalue_vs_ideal_same_n']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for flag in ("--port", "--original", "--noise", "--control"):
        parser.add_argument(flag, type=lambda p: Path(p).resolve(), required=True)
    args = parser.parse_args()
    report = {
        "inputs": {k: str(v) for k, v in vars(args).items()},
        "port": port_table(args.port, args.original),
        "noise": noise_table([args.noise, args.control]),
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "merlin_statistics.json").write_text(json.dumps(report, indent=2))
    (RESULTS_DIR / "merlin_statistics.md").write_text(markdown(report))
    print(markdown(report))


if __name__ == "__main__":
    main()
