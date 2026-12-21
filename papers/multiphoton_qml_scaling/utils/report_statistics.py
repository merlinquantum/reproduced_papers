"""Build the Phase 03 statistics tables from structured artifacts only.

Usage::

    python utils/report_statistics.py --recompute <run> --capacity-m6 <run> \
        --capacity-m10 <run> --capacity-grid <run> --e6-spsa <sweep> --e6e7-adam <sweep> \
        --e8 <sweep> --e8b <sweep> --e9 <sweep> --e11 <sweep>

Writes ``results/statistics.json`` (full precision) and ``results/statistics.md``
(rounded tables for the README). Metric-learning comparisons with the authors' stored
100-seed logs use the test loss at the 300-epoch horizon and a two-sample
Kolmogorov-Smirnov test plus a Mann-Whitney U test per condition; differences between
photon numbers in our runs use Welch t-tests on the same per-seed values.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from plot_common import RESULTS_DIR, load_json, padded, sweep_runs
from scipy import stats

HORIZON = 300


def horizon_values(sweep_dir: Path) -> dict[tuple[float, int], np.ndarray]:
    grouped: dict[tuple[float, int], list[float]] = {}
    for run in sweep_runs(sweep_dir):
        candidate = run["candidate"]
        key = (candidate.get("training.threshold", 0.9), candidate["model.n_photons"])
        curve = np.load(run["path"] / "curves.npz")["test_loss"]
        grouped.setdefault(key, []).append(float(padded(curve, HORIZON)[-1]))
    return {key: np.asarray(values) for key, values in grouped.items()}


def mean_std_ci(values: np.ndarray) -> dict[str, float]:
    mean = float(values.mean())
    std = float(values.std(ddof=1))
    half = float(stats.t.ppf(0.975, values.size - 1) * std / math.sqrt(values.size))
    return {
        "n_seeds": int(values.size),
        "mean": mean,
        "std": std,
        "ci95": [mean - half, mean + half],
    }


def metric_tables(args, recompute: np.lib.npyio.NpzFile) -> dict:
    tables = {}
    for name, sweeps in (
        ("E8_released_code", [args.e8]),
        ("E8b_E9_stored_log_settings", [args.e9, args.e8b]),
    ):
        ours = {}
        for sweep in sweeps:
            ours.update(horizon_values(sweep))
        rows = []
        for threshold, n_photons in sorted(ours):
            values = ours[(threshold, n_photons)]
            stored = recompute[
                f"simlog_{threshold:.2f}_photon_{n_photons}_final_test_loss"
            ]
            rows.append(
                {
                    "threshold": threshold,
                    "n_photons": n_photons,
                    "ours": mean_std_ci(values),
                    "stored": mean_std_ci(np.asarray(stored)),
                    "ks_pvalue": float(stats.ks_2samp(values, stored).pvalue),
                    "mannwhitney_pvalue": float(
                        stats.mannwhitneyu(values, stored).pvalue
                    ),
                }
            )
        trend = {}
        for threshold in sorted({t for t, _ in ours}):
            means = {
                n: float(ours[(threshold, n)].mean())
                for n in range(1, 6)
                if (threshold, n) in ours
            }
            best = min(means, key=means.get)
            adjacent = {
                f"{n}->{n + 1}": float(
                    stats.ttest_ind(
                        ours[(threshold, n)], ours[(threshold, n + 1)], equal_var=False
                    ).pvalue
                )
                for n in range(1, 5)
                if (threshold, n + 1) in ours
            }
            trend[str(threshold)] = {
                "lowest_mean_n": best,
                "monotone_decreasing": all(
                    means[n + 1] < means[n] for n in range(1, 5) if n + 1 in means
                ),
                "welch_pvalue_adjacent": adjacent,
            }
        tables[name] = {"rows": rows, "trend_in_n": trend}
    return tables


def unitary_table(sweep_dir: Path) -> list[dict]:
    rows = []
    for row in load_json(sweep_dir / "summary.json")["candidates"]:
        aggregate = row["aggregate"]
        entry = {
            "n_photons": row["candidate"]["task.n_photons"],
            "n_states": row["candidate"]["task.n_states"],
            "runs": row["successful_runs"],
            "success_rate": aggregate["success_rate_final"],
            "wilson95": aggregate["success_rate_final_wilson95"],
            "median_closeness_eq8": aggregate["final_closeness_eq8"]["median"],
            "median_closeness_identity_permutation": aggregate[
                "final_closeness_identity_permutation"
            ]["median"],
        }
        if "second_round" in aggregate:
            entry["second_round_full_success"] = aggregate["second_round"][
                "success_rate_full"
            ]
        rows.append(entry)
    return sorted(rows, key=lambda r: (r["n_photons"], r["n_states"]))


def hardware_ansatz_table(sweep_dir: Path, recompute: np.lib.npyio.NpzFile) -> dict:
    grouped: dict[str, list[np.ndarray]] = {}
    for run in sweep_runs(sweep_dir):
        grouped.setdefault(run["candidate"]["model.input_state"], []).append(
            np.load(run["path"] / "curves.npz")["test_pair_accuracy"][180]
        )
    simulated = {
        state: mean_std_ci(np.asarray(values)) for state, values in grouped.items()
    }
    for state, values in grouped.items():
        simulated[state]["min"] = float(np.min(values))
        simulated[state]["max"] = float(np.max(values))
    hardware = {}
    for run_name in ("n=1_0.9", "n=2_0.9"):
        steps = recompute[f"metric_{run_name}_test_step"]
        accuracy = recompute[f"metric_{run_name}_test_pair_accuracy"]
        hardware[run_name] = float(accuracy[list(steps).index(180)])
    return {
        "step": 180,
        "simulated_test_pair_accuracy": simulated,
        "hardware_test_pair_accuracy": hardware,
    }


def capacity_summary(m6: Path, m10: Path, grid: Path) -> dict:
    m6_metrics, m10_metrics, grid_metrics = (
        load_json(p / "metrics.json") for p in (m6, m10, grid)
    )
    critical = m10_metrics["critical_data_size"] + grid_metrics["critical_data_size"]
    return {
        "fig2c_s1_all_plateaus_match_eq6": m6_metrics["all_plateaus_match_eq6"],
        "eq6_points_checked": len(m10_metrics["rows"]) + len(grid_metrics["rows"]),
        "eq6_all_match": all(c["rank_matches_eq6_everywhere"] for c in critical),
        "eq7_matches_observed": sum(c["observed"] == c["eq7"] for c in critical),
        "floor_form_matches_observed": sum(
            c["observed"] == max(2, (c["n_modes"] - 1) // c["n_photons"] + 1)
            for c in critical
        ),
        "critical_cases": len(critical),
        "m10_critical": m10_metrics["critical_data_size"],
    }


def markdown(report: dict) -> str:
    lines = ["# Phase 03 statistics (generated by utils/report_statistics.py)", ""]
    cap = report["capacity"]
    lines += [
        "## Capacity (exact numerics)",
        "",
        f"- Fig. 2c / S1 plateaus equal Eq. 6: {cap['fig2c_s1_all_plateaus_match_eq6']}",
        f"- Maximal-rank points equal Eq. 6: {cap['eq6_all_match']} ({cap['eq6_points_checked']} (m, n, L) points)",
        f"- Critical size L_c: Eq. 7 matches {cap['eq7_matches_observed']}/{cap['critical_cases']} (m, n) cases;"
        f" floor((m-1)/n) + 1 matches {cap['floor_form_matches_observed']}/{cap['critical_cases']}",
        "",
        "## Unitary learning (m = 5, 20 targets x 5 initializations)",
        "",
        "| Protocol | n | L | Success (C_M < 0.01) | Wilson 95 % | Median C_M (Eq. 8) | Median identity-perm. | Full unitary after round 2 |",
        "|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for protocol, rows in (
        ("SPSA", report["unitary_spsa"]),
        ("Adam", report["unitary_adam"]),
    ):
        for r in rows:
            full = r.get("second_round_full_success")
            lines.append(
                f"| {protocol} | {r['n_photons']} | {r['n_states']} | {r['success_rate']:.2f} | "
                f"[{r['wilson95'][0]:.2f}, {r['wilson95'][1]:.2f}] | {r['median_closeness_eq8']:.4f} | "
                f"{r['median_closeness_identity_permutation']:.3f} | {'' if full is None else f'{full:.2f}'} |"
            )
    for name, table in report["metric_learning"].items():
        lines += [
            "",
            f"## Metric learning: {name} (test loss at epoch 300, 100 seeds)",
            "",
            "| t | n | Ours mean +- std | Ours 95 % CI | Stored mean +- std | KS p | MW p |",
            "|---:|---:|---|---|---|---:|---:|",
        ]
        for r in table["rows"]:
            o, s = r["ours"], r["stored"]
            lines.append(
                f"| {r['threshold']} | {r['n_photons']} | {o['mean']:.5f} +- {o['std']:.5f} | "
                f"[{o['ci95'][0]:.5f}, {o['ci95'][1]:.5f}] | {s['mean']:.5f} +- {s['std']:.5f} | "
                f"{r['ks_pvalue']:.3f} | {r['mannwhitney_pvalue']:.3f} |"
            )
        lines += [
            "",
            "| t | lowest-loss n | monotone 1..5 | Welch p (n -> n+1) |",
            "|---:|---:|---|---|",
        ]
        for threshold, trend in table["trend_in_n"].items():
            pvalues = ", ".join(
                f"{k}: {v:.2g}" for k, v in trend["welch_pvalue_adjacent"].items()
            )
            lines.append(
                f"| {threshold} | {trend['lowest_mean_n']} | {trend['monotone_decreasing']} | {pvalues} |"
            )
    hardware = report["hardware_ansatz"]
    lines += [
        "",
        "## Hardware-ansatz SPSA (E11), test pairwise accuracy at step 180",
        "",
        "| Input | Simulated mean +- std (20 seeds) | range | Hardware (1 run) |",
        "|---|---|---|---:|",
    ]
    hardware_key = {"hardware_n2": "n=2_0.9", "hardware_n1": "n=1_0.9"}
    for state, values in hardware["simulated_test_pair_accuracy"].items():
        measured = hardware["hardware_test_pair_accuracy"].get(
            hardware_key.get(state, ""), None
        )
        lines.append(
            f"| {state} | {values['mean']:.4f} +- {values['std']:.4f} | [{values['min']:.4f}, {values['max']:.4f}] | "
            f"{'' if measured is None else f'{measured:.4f}'} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for flag in (
        "--recompute",
        "--capacity-m6",
        "--capacity-m10",
        "--capacity-grid",
        "--e6-spsa",
        "--e6e7-adam",
        "--e8",
        "--e8b",
        "--e9",
        "--e11",
    ):
        parser.add_argument(flag, type=lambda p: Path(p).resolve(), required=True)
    args = parser.parse_args()
    recompute = np.load(args.recompute / "curves.npz")
    report = {
        "inputs": {k: str(v) for k, v in vars(args).items()},
        "capacity": capacity_summary(
            args.capacity_m6, args.capacity_m10, args.capacity_grid
        ),
        "unitary_spsa": unitary_table(args.e6_spsa),
        "unitary_adam": unitary_table(args.e6e7_adam),
        "metric_learning": metric_tables(args, recompute),
        "hardware_ansatz": hardware_ansatz_table(args.e11, recompute),
        "hardware_recompute": load_json(args.recompute / "metrics.json")["unitary"],
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "statistics.json").write_text(json.dumps(report, indent=2))
    (RESULTS_DIR / "statistics.md").write_text(markdown(report))
    print(f"wrote {RESULTS_DIR / 'statistics.json'} and statistics.md")


if __name__ == "__main__":
    main()
