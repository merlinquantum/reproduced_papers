"""Phase 5: global-vs-local comparison table, built from run and sweep artifacts.

Applies the decision rules predeclared for the Phase 5 comparison (README) to the
validated Phase 3 (qubit) and Phase 4 (MerLin adaptation) evidence. It reuses
the per-experiment aggregation functions of ``utils/plot_*.py`` so every value
is recomputed at full precision from ``metrics.json`` / ``run_status.json``,
and it refuses incomplete inputs: every planned run must be COMPLETED.

Writes to ``results/``:

- ``phase5_comparison.csv`` and ``phase5_comparison.md``: one row per
  (claim, experiment, series) with the global and local statistics, their
  seed variability, the decision and the comparison status;
- ``phase5_timing.csv``: per-experiment run count and summed run durations.

Usage (repo root; all paths are run or sweep directories)::

    python papers/cost_function_barren_plateaus/utils/build_comparison_table.py \\
        --e6-first <3 runs> --e6-last <3 runs> --e6-deep <3 runs> --e7 <3 runs> \\
        --e3 <sweep> --e4 <sweep> --p1-fock <3 runs> --p1-unbunched <3 runs> \\
        --p2 <sweep> --p3 <sweep>
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
from datetime import datetime
from pathlib import Path

import _paths  # noqa: F401
import numpy as np
import plot_autoencoder_variance
import plot_fig5_training
import plot_fig6_depth
import plot_photonic_depth
import plot_photonic_training
import plot_photonic_variance
import plot_theorems_haar_variance
from cost_function_barren_plateaus.lib.aggregate import load_completed_run, load_sweep
from cost_function_barren_plateaus.lib.figure_output import RESULTS_DIR
from cost_function_barren_plateaus.lib.statistics import wilson_interval
from scipy.stats import fisher_exact

EXPONENTIAL_MIN_R_SQUARED = 0.95
LOCAL_TO_GLOBAL_MAX_SLOPE_RATIO = 1 / 3
TRAINED_THRESHOLD = 1e-2
E3_POOLED_MIN_N_B = 25
P2_POOLED_MIN_PHOTONS = 6
FISHER_ALPHA = 0.05
EXPECTED_RUNS = {
    "E6 first-layer": 3,
    "E6 last-layer": 3,
    "E6 deep": 3,
    "E7": 3,
    "E3": 120,
    "E4": 90,
    "P1 FOCK": 3,
    "P1 UNBUNCHED": 3,
    "P2": 60,
    "P3": 54,
}
QUBIT = "qubit reproduction (Phase 3)"
MERLIN = "MerLin adaptation (Phase 4)"


def _decay_class(slope_r2: float, power_r2: float) -> str:
    if slope_r2 >= EXPONENTIAL_MIN_R_SQUARED and slope_r2 > power_r2:
        return "exponential"
    return "polynomial" if power_r2 > slope_r2 else "undetermined"


def _contrast(global_fit: dict, local_fit: dict, slope_key: str) -> str:
    global_class = _decay_class(
        global_fit["exponential_r_squared"], global_fit["power_law_r_squared"]
    )
    local_class = _decay_class(
        local_fit["exponential_r_squared"], local_fit["power_law_r_squared"]
    )
    ratio = local_fit[slope_key] / global_fit[slope_key]
    if global_class == "exponential" and (
        local_class == "polynomial" or abs(ratio) <= LOCAL_TO_GLOBAL_MAX_SLOPE_RATIO
    ):
        return "contrast supported"
    if global_class == "exponential" and local_class == "exponential":
        return "both exponential"
    return "contrast not detected"


DEEP_CONTROL_OUTCOME = {
    "both exponential": "C3 supported: local cost also exponential at depth",
    "contrast supported": "C3 not reproduced: local cost stays polynomial at depth",
    "contrast not detected": "C3 undetermined",
}


def _decision(claim: str, classification: str) -> str:
    """Word the decay classification as the outcome of the row's claim (deep rows test C3)."""
    if claim.startswith("C3"):
        return DEEP_CONTROL_OUTCOME[classification]
    return classification


def _seed_spread(values: list[float]) -> str:
    array = np.asarray(values, float)
    return (
        f"{array.mean():+.3f} ± {array.std(ddof=1):.3f}"
        if array.size > 1
        else f"{array[0]:+.3f}"
    )


def _require_count(label: str, observed: int) -> str:
    expected = EXPECTED_RUNS[label]
    if observed != expected:
        raise ValueError(f"{label}: {observed} completed runs, expected {expected}")
    return f"{observed}/{expected}"


def variance_rows(
    label,
    claim,
    system,
    scope,
    runs,
    table_fn,
    fits_fn,
    series_key,
    slope_key,
    resources,
):
    """Seed-mean fits plus per-seed slope spread for every series of a variance experiment."""
    count = _require_count(label, len(runs))
    fits = fits_fn(table_fn(runs))
    per_seed = [fits_fn(table_fn([run])) for run in runs]
    rows = []
    for series in dict.fromkeys(fit[series_key] for fit in fits):
        by_cost = {fit["cost"]: fit for fit in fits if fit[series_key] == series}
        seed_fits = [
            {fit["cost"]: fit for fit in seed if fit[series_key] == series}
            for seed in per_seed
        ]
        global_fit, local_fit = by_cost["global"], by_cost["local"]
        rows.append(
            {
                "claim": claim,
                "experiment": label,
                "series": series,
                "system": system,
                "scope": scope,
                "runs": count,
                "metric": "Var dC vs size: log10 slope per unit (global) | power exponent (local)",
                "global_value": global_fit[slope_key],
                "global_detail": f"R2_exp {global_fit['exponential_r_squared']:.3f}, R2_pow {global_fit['power_law_r_squared']:.3f}",
                "global_seed_spread": _seed_spread(
                    [s["global"][slope_key] for s in seed_fits]
                ),
                "local_value": local_fit["power_law_exponent"],
                "local_detail": f"log10 slope {local_fit[slope_key]:+.3f}, R2_exp {local_fit['exponential_r_squared']:.3f}, R2_pow {local_fit['power_law_r_squared']:.3f}",
                "local_seed_spread": _seed_spread(
                    [s["local"]["power_law_exponent"] for s in seed_fits]
                ),
                "decision": _decision(
                    claim, _contrast(global_fit, local_fit, slope_key)
                ),
                "resources": resources,
            }
        )
    return rows


def photonic_variance_rows(label, runs, resources):
    count = _require_count(label, len(runs))
    rows = plot_photonic_variance.build_table(runs)
    fits = plot_photonic_variance.build_fits(rows)
    per_seed = [
        plot_photonic_variance.build_fits(plot_photonic_variance.build_table([run]))
        for run in runs
    ]
    parameter = "first_centre_theta"
    output = []
    for depth_rule in ("1", "2", "4", "m"):
        pick = {
            fit["cost"]: fit
            for fit in fits
            if fit["depth_rule"] == depth_rule and fit["parameter"] == parameter
        }
        seeds = [
            {
                fit["cost"]: fit
                for fit in seed
                if fit["depth_rule"] == depth_rule and fit["parameter"] == parameter
            }
            for seed in per_seed
        ]
        output.append(
            {
                "claim": "C1+C2" if depth_rule != "m" else "C3 (deep control)",
                "experiment": label,
                "series": f"d = {depth_rule}" if depth_rule != "m" else "d = m = 2n",
                "system": MERLIN,
                "scope": "reduced-scope validation, simulation, n = 2-8 photons",
                "runs": count,
                "metric": "Var dC/dtheta (first-column centre cell) vs photons: log10 slope (global) | power exponent (local)",
                "global_value": pick["global"]["log10_slope_per_photon"],
                "global_detail": f"R2_exp {pick['global']['exponential_r_squared']:.3f}, R2_pow {pick['global']['power_law_r_squared']:.3f}, reliable points {pick['global']['points_reliable']}",
                "global_seed_spread": _seed_spread(
                    [
                        s["global"]["log10_slope_per_photon"]
                        for s in seeds
                        if "log10_slope_per_photon" in s["global"]
                    ]
                ),
                "local_value": pick["local"]["power_law_exponent"],
                "local_detail": f"log10 slope {pick['local']['log10_slope_per_photon']:+.3f}, R2_exp {pick['local']['exponential_r_squared']:.3f}, R2_pow {pick['local']['power_law_r_squared']:.3f}",
                "local_seed_spread": _seed_spread(
                    [s["local"]["power_law_exponent"] for s in seeds]
                ),
                "decision": _decision(
                    "C1+C2" if depth_rule != "m" else "C3",
                    _contrast(pick["global"], pick["local"], "log10_slope_per_photon"),
                ),
                "resources": resources,
            }
        )
    return output


def _fisher_row(
    label, claim, system, scope, count, pooled_rule, trained, resources, extra=""
):
    table = [
        [trained["global"][0], trained["global"][1] - trained["global"][0]],
        [trained["local"][0], trained["local"][1] - trained["local"][0]],
    ]
    _, p_global_lower = fisher_exact(table, alternative="less")
    supported = (
        trained["global"][0] / trained["global"][1]
        < trained["local"][0] / trained["local"][1]
        and p_global_lower < FISHER_ALPHA
    )
    ci = {cost: wilson_interval(*trained[cost]) for cost in ("global", "local")}
    return {
        "claim": claim,
        "experiment": label,
        "series": pooled_rule,
        "system": system,
        "scope": scope,
        "runs": count,
        "metric": f"fraction trained (final exact cost <= {TRAINED_THRESHOLD:g}); one-sided Fisher (global lower)",
        "global_value": trained["global"][0] / trained["global"][1],
        "global_detail": f"{trained['global'][0]}/{trained['global'][1]}",
        "global_seed_spread": f"Wilson 95% [{ci['global'][0]:.3f}, {ci['global'][1]:.3f}]",
        "local_value": trained["local"][0] / trained["local"][1],
        "local_detail": f"{trained['local'][0]}/{trained['local'][1]}; Fisher p = {p_global_lower:.2g}{extra}",
        "local_seed_spread": f"Wilson 95% [{ci['local'][0]:.3f}, {ci['local'][1]:.3f}]",
        "decision": "contrast supported" if supported else "contrast not detected",
        "resources": resources,
    }


def e3_row(sweep):
    count = _require_count("E3", len(sweep["runs"]))
    rows = plot_fig5_training.run_rows(sweep)
    trained = {}
    for cost in ("global", "local"):
        group = [r for r in rows if r["cost"] == cost and r["n_b"] >= E3_POOLED_MIN_N_B]
        trained[cost] = (
            sum(r["final_exact_training_cost"] <= TRAINED_THRESHOLD for r in group),
            len(group),
        )
    return _fisher_row(
        "E3",
        "C7 (Fig. 5)",
        QUBIT,
        "paper-accurate settings, substituted optimizer details, 5 seeds",
        count,
        f"pooled n_B >= {E3_POOLED_MIN_N_B}",
        trained,
        "L = 2 RY-CZ ansatz, n_A = 1, n_B = 25-100 (26-101 qubits); same params, seeds, optimizer, shot cap 1e5",
    )


def p2_rows(sweep):
    count = _require_count("P2", len(sweep["runs"]))
    rows = plot_photonic_training.run_rows(sweep)
    summary = plot_photonic_training.summary_rows(
        rows, len(sweep["spec"]["seeds"]), TRAINED_THRESHOLD
    )
    checks = plot_photonic_training.predeclared_checks(
        rows, summary, P2_POOLED_MIN_PHOTONS, TRAINED_THRESHOLD
    )
    pooled = checks["pooled_trained"]
    trained = {
        cost: (pooled[cost]["trained"], pooled[cost]["runs"])
        for cost in ("global", "local")
    }
    scope = "reduced-scope validation, simulation, n = 3-8 photons, 5 seeds"
    resources = "d = 2 mesh, m = 2n modes, FOCK, threshold detection; same phases, seeds, optimizer, shot cap 1e5"
    fisher = _fisher_row(
        "P2",
        "C7 (Fig. 5 analogue)",
        MERLIN,
        scope,
        count,
        f"pooled n >= {P2_POOLED_MIN_PHOTONS}",
        trained,
        resources,
    )
    slopes = checks["median_shots_to_cost_0.1_fits"]
    shots = {
        "claim": "C7 (Fig. 5 analogue)",
        "experiment": "P2",
        "series": "shots to exact C <= 0.1",
        "system": MERLIN,
        "scope": scope,
        "runs": count,
        "metric": "log10 slope per photon of the median cumulative shots to C <= 0.1 (crossing runs only)",
        "global_value": slopes["global"]["log10_slope_per_photon"],
        "global_detail": f"R2 {slopes['global']['r_squared']:.3f}; n used {slopes['global']['n_photons_used']}, runs {slopes['global']['runs_used']}",
        "global_seed_spread": "medians over crossing runs",
        "local_value": slopes["local"]["log10_slope_per_photon"],
        "local_detail": f"R2 {slopes['local']['r_squared']:.3f}; n used {slopes['local']['n_photons_used']}, runs {slopes['local']['runs_used']}",
        "local_seed_spread": "medians over crossing runs",
        "decision": "contrast supported"
        if checks["global_shots_grow_faster"]
        else "contrast not detected",
        "resources": resources,
    }
    return [fisher, shots]


def depth_row(
    label, claim, system, scope, count, slope, r2, detail, decision, resources
):
    return {
        "claim": claim,
        "experiment": label,
        "series": "shots to C_L = 0.05 vs depth",
        "system": system,
        "scope": scope,
        "runs": count,
        "metric": "log10 slope per depth unit of the median shots to C_L = 0.05 (growth factor)",
        "global_value": math.nan,
        "global_detail": "N/A (single-cost scaling claim)",
        "global_seed_spread": "",
        "local_value": slope,
        "local_detail": f"x{10**slope:.2f} per unit, R2 {r2:.3f}; {detail}",
        "local_seed_spread": "min-max over crossing seeds in results/*_depth*.csv",
        "decision": decision,
        "resources": resources,
    }


def e4_row(sweep):
    count = _require_count("E4", len(sweep["runs"]))
    rows, _ = plot_fig6_depth.build_table(sweep)
    fit = next(
        f
        for f in plot_fig6_depth.build_fits(rows)
        if f["threshold"] == 0.05 and f["quantity"] == "shots_median"
    )
    return depth_row(
        "E4",
        "C8 (Fig. 6)",
        QUBIT,
        "paper-accurate settings, substituted optimizer details, 9 seeds",
        count,
        fit["log10_slope_per_layer"],
        fit["r_squared"],
        "paper Fig. 6: x1.38 per layer (read from figure)",
        "trend supported" if fit["log10_slope_per_layer"] > 0 else "trend not detected",
        "n_B = 10 (11 qubits), L = 2-20 layers",
    )


def p3_row(sweep):
    count = _require_count("P3", len(sweep["runs"]))
    rows = plot_photonic_depth.run_rows(sweep)
    table, _ = plot_photonic_depth.depth_rows(sweep, rows)
    verdict = plot_photonic_depth.depth_trend_verdict(rows, table, 0.05)
    return depth_row(
        "P3",
        "C8 (Fig. 6 analogue)",
        MERLIN,
        "reduced-scope validation, simulation, n = 6 photons, 9 seeds",
        count,
        verdict["log10_slope_per_column"],
        verdict["r_squared"],
        f"x{verdict['growth_factor_per_two_columns']:.2f} per 2 columns; Spearman rho {verdict['spearman_rho']:.2f}, p {verdict['spearman_p_one_sided']:.1e}",
        "trend supported"
        if verdict["verdict"] == "trend reproduced"
        else verdict["verdict"],
        "m = 12 modes, mesh depth 2-12 columns (18-132 phases)",
    )


def _duration_seconds(run_dir: Path) -> float:
    status = json.loads((Path(run_dir) / "run_status.json").read_text(encoding="utf-8"))
    start = datetime.fromisoformat(status["started_at"].replace("Z", "+00:00"))
    end = datetime.fromisoformat(status["completed_at"].replace("Z", "+00:00"))
    return (end - start).total_seconds()


def timing_rows(groups: dict[str, list[Path]], workers: dict[str, str]) -> list[dict]:
    rows = []
    for label, run_dirs in groups.items():
        durations = [_duration_seconds(path) for path in run_dirs]
        rows.append(
            {
                "experiment": label,
                "runs": len(durations),
                "summed_run_seconds": round(sum(durations), 1),
                "median_run_seconds": round(float(np.median(durations)), 1),
                "max_run_seconds": round(max(durations), 1),
                "parallel_workers": workers[label],
                "hardware": "Apple macOS, 10 CPU cores, 16 GB RAM, 1 thread per process, CPU float64",
            }
        )
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _markdown(rows: list[dict]) -> str:
    def fmt(value):
        return (
            f"{value:+.3f}"
            if isinstance(value, float) and math.isfinite(value)
            else ("—" if isinstance(value, float) else str(value))
        )

    header = "| Claim | Exp. | Series | System | Runs | Global | Global seed spread | Local | Local seed spread | Decision |\n"
    header += "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
    lines = [
        f"| {r['claim']} | {r['experiment']} | {r['series']} | {r['system']} | {r['runs']} | "
        f"{fmt(r['global_value'])} ({r['global_detail']}) | {r['global_seed_spread']} | "
        f"{fmt(r['local_value'])} ({r['local_detail']}) | {r['local_seed_spread']} | {r['decision']} |"
        for r in rows
    ]
    return header + "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for flag in (
        "--e6-first",
        "--e6-last",
        "--e6-deep",
        "--e7",
        "--p1-fock",
        "--p1-unbunched",
    ):
        parser.add_argument(flag, nargs="+", required=True, type=Path)
    for flag in ("--e3", "--e4", "--p2", "--p3"):
        parser.add_argument(flag, required=True, type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    def runs(paths):
        return [load_completed_run(path) for path in paths]

    sweeps = {
        name: load_sweep(getattr(args, name)) for name in ("e3", "e4", "p2", "p3")
    }
    for name, sweep in sweeps.items():
        if sweep["not_completed"]:
            raise ValueError(f"{name}: runs not completed {sweep['not_completed']}")

    haar = (
        plot_theorems_haar_variance.build_table,
        plot_theorems_haar_variance.build_fits,
    )
    rows = []
    for label, paths, claim in (
        ("E6 first-layer", args.e6_first, "C1+C2 (Thms 1-2)"),
        ("E6 last-layer", args.e6_last, "C1+C2 (Thms 1-2)"),
        ("E6 deep", args.e6_deep, "C3 (deep control)"),
    ):
        rows += variance_rows(
            label,
            claim,
            QUBIT,
            "paper-accurate theorem test (extension), 3 seeds, n = 4-40",
            runs(paths),
            *haar,
            "series",
            "log10_slope_per_qubit",
            "ALA of Haar 2-qubit blocks; same circuits and parameters for both costs",
        )
    rows += variance_rows(
        "E7",
        "C11",
        QUBIT,
        "paper-accurate ansatz (extension), 3 seeds, n_B = 4-100",
        runs(args.e7),
        plot_autoencoder_variance.build_table,
        plot_autoencoder_variance.build_fits,
        "parameter_rule",
        "log10_slope_per_trash_qubit",
        "L = 2 RY-CZ autoencoder ansatz; same parameters for both costs",
    )
    rows.append(e3_row(sweeps["e3"]))
    rows.append(e4_row(sweeps["e4"]))
    rows += photonic_variance_rows(
        "P1 FOCK",
        runs(args.p1_fock),
        "mesh d in {1,2,4,2n}, m = 2n, FOCK, threshold detection; same phases for both costs",
    )
    rows += photonic_variance_rows(
        "P1 UNBUNCHED", runs(args.p1_unbunched), "as P1 FOCK, postselected on n clicks"
    )
    rows += p2_rows(sweeps["p2"])
    rows.append(p3_row(sweeps["p3"]))

    groups = {
        "E6 first-layer": args.e6_first,
        "E6 last-layer": args.e6_last,
        "E6 deep": args.e6_deep,
        "E7": args.e7,
        "P1 FOCK": args.p1_fock,
        "P1 UNBUNCHED": args.p1_unbunched,
    }
    for label, name in (("E3", "e3"), ("E4", "e4"), ("P2", "p2"), ("P3", "p3")):
        groups[label] = [run["run_dir"] for run in sweeps[name]["runs"]]
    workers = dict.fromkeys(groups, "1 per run; seeds run 1-3 in parallel")
    workers.update(
        {
            "E3": "4 (sweep)",
            "E4": "4 (sweep)",
            "P2": "3 (sweep)",
            "P3": "3 (sweep)",
            "P1 FOCK": "2",
            "P1 UNBUNCHED": "2",
        }
    )
    timing = timing_rows(groups, workers)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    _write_csv(RESULTS_DIR / "phase5_comparison.csv", rows)
    (RESULTS_DIR / "phase5_comparison.md").write_text(_markdown(rows), encoding="utf-8")
    _write_csv(RESULTS_DIR / "phase5_timing.csv", timing)
    for row in rows:
        logging.info(
            "ROW | %s | %s | %s | %s",
            row["experiment"],
            row["series"],
            row["decision"],
            row["runs"],
        )
    for row in timing:
        logging.info("TIMING | %s", row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
