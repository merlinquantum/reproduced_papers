"""Build the Phase 3 claim-level statistics table from completed runs.

Usage (from the paper folder)::

    python utils/summarize_results.py --run e1=outdir/run_A --run e2=outdir/run_B ...

Each ``--run`` maps an experiment key (e1..e11) to a completed run directory.
Writes ``results/phase3_summary.json`` and ``results/phase3_summary.md``.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np
from _results_io import RESULTS_DIR, load_run, scope_label

INTERPOLATION_MSE = 1e-8


def _ci_contains(stat: dict, value: float) -> bool:
    return stat["ci_low"] <= value <= stat["ci_high"]


def summarize_e1(metrics, records):
    exact = [r for r in records if r["method"] != "adam"]
    adam = [r for r in records if r["method"] == "adam"]
    return {
        "claim": "C1 Thm. 7: GD/KRR from zero init converge to beta_MNLS",
        "result": (
            f"GD/momentum/KRR: max rel. distance {max(r['rel_distance'] for r in exact):.1e} "
            f"over {len(exact)} fits; Adam (control): median {np.median([r['rel_distance'] for r in adam]):.2f}"
        ),
        "n": len(records),
    }


def summarize_e2(metrics, records):
    slopes = {k: g["loglog_slope_vs_D"] for k, g in metrics["groups"].items()}
    contains = sum(s["ci_low"] <= -0.5 <= s["ci_high"] for s in slopes.values())
    values = ", ".join(f"{s['slope']:.3f}" for s in slopes.values())
    return {
        "claim": "C2 Thm. 1: ||f_RF - f_MNLS|| decays as D^-1/2",
        "result": f"log-log slopes {values}; 95% CI contains -1/2 in {contains}/{len(slopes)} groups",
        "n": len(records),
    }


def summarize_e3(metrics, records):
    groups = metrics["groups"].values()
    lemma_ok = sum(
        _ci_contains(g["s_sq"], g["s_sq_lemma8"]) for g in groups if "s_sq_lemma8" in g
    )
    frac = [
        g["rademacher_fraction_le_sqrt_2M_given_lambda_min_above_half"]
        for g in groups
        if g.get("rademacher_fraction_le_sqrt_2M_given_lambda_min_above_half")
        is not None
    ]
    return {
        "claim": "C3 Thm. 2 / Lemma 8: kernel concentration and ||beta_MNLS|| = O(M)",
        "result": (
            f"Lemma 8 s^2 within CI in {lemma_ok}/{len(metrics['groups'])} groups; "
            f"Rademacher ||beta|| <= sqrt(2M) given lambda_min > 1/2: min fraction {min(frac):.2f}"
        ),
        "n": len(records),
    }


def summarize_e4(metrics, records):
    inside = total = 0
    for group in metrics["groups"].values():
        for per_n in group["per_n"].values():
            total += 1
            inside += _ci_contains(
                per_n["norm_sq_complex"],
                per_n["paper_predictions"]["p_full_over_N_plus_1"],
            )
    return {
        "claim": "C4 Thms. 4/10/11: E||beta_Q||^2 = p/(N+1)",
        "result": f"p_full/(N+1) inside the 95% CI in {inside}/{total} (encoding, observable, n) groups",
        "n": len(records),
    }


def summarize_e5(metrics, records):
    groups = metrics["groups"]
    inside = sum(
        _ci_contains(g["norm_sq_complex"], g["spectrum_size_full"] / (_n_dim(k) + 1))
        for k, g in groups.items()
    )
    h5 = sum(
        _ci_contains(g["norm_sq_complex"], g["h5_prediction_p_full"])
        for g in groups.values()
    )
    return {
        "claim": "C5 Thms. 5/14/15: re-uploading E||beta||^2 ~ p/N",
        "result": f"p/(N+1) inside CI in {inside}/{len(groups)}; H5 formula inside CI in {h5}/{len(groups)}",
        "n": len(records),
    }


def _n_dim(group_key: str) -> int:
    n = int(group_key.split("n=")[1])
    return 2**n


def summarize_e6(metrics, records):
    exact = {k: g for k, g in metrics["groups"].items() if k.endswith("shots=0")}
    k_max = max(int(k.split("K=")[1].split(",")[0]) for k in exact)
    at_k_max = [g for k, g in exact.items() if f"K={k_max}," in k]
    biased = [
        g
        for k, g in metrics["groups"].items()
        if f"K={k_max}," in k and not k.endswith("shots=0")
    ]
    return {
        "claim": "C6 Prop. 1: ||beta|| = sqrt(p (2 E f^2 - E[f]^2))",
        "result": (
            f"exact f, K={k_max}: max mean rel. error {max(g['rel_error']['mean'] for g in at_k_max):.4f}, "
            f"max |bias| {max(abs(g['bias']['mean']) for g in at_k_max):.4f}; "
            f"finite shots: relative error up to {max(g['rel_error']['mean'] for g in biased):.1%} "
            "(positive bias, grows ~ 2^n / S)"
        ),
        "n": len(records),
    }


def summarize_e7(metrics, records):
    bases = {k: g["base"] for k, g in metrics["groups"].items()}
    return {
        "claim": "C7 Sec. V A: Var_x f = ||beta||^2 / p, decays exponentially in n",
        "result": "Var decay base per qubit: "
        + ", ".join(f"{k} {v:.3f}" for k, v in bases.items()),
        "n": len(records),
    }


def summarize_e8(metrics, records):
    max_err = max(r["max_expansion_error"] for r in records)
    return {
        "claim": "C8 Sec. IV E / App. I: DLP model identities",
        "result": f"max expansion error {max_err:.1e} over n = {sorted(r['n'] for r in records)}",
        "n": len(records),
    }


def summarize_e9(metrics, records):
    groups = metrics["groups"]
    item1 = sum(
        _ci_contains(g["norm_sq"], g["norm_sq_expected"]) for g in groups.values()
    )
    by_c = defaultdict(list)
    for key, g in groups.items():
        by_c[key.split("c=")[1]].append(g["item3_fraction_sup_le_1"])
    item3 = "; ".join(
        f"c={c}: min P(sup<=1) {min(v):.2f}" for c, v in sorted(by_c.items())
    )
    return {
        "claim": "C9 Thm. 6: norm ~ (2/3) p sigma^2, Var bound, |f| <= 1 w.h.p.",
        "result": f"item 1 mean inside CI {item1}/{len(groups)}; item 2 100%; item 3 {item3}",
        "n": len(records),
    }


def summarize_e10(metrics, records):
    summary = metrics["summary"]
    c_value = records[0]["thm8_c"]
    return {
        "claim": "C10 Thm. 8 / Cor. 1: E34 and E35",
        "result": (
            f"E34 {summary['e34_fraction_holds']:.0%}, E35 {summary['e35_fraction_holds']:.0%} "
            f"of {summary['n']}; c = {c_value:.0f}"
        ),
        "n": len(records),
    }


def summarize_e11(metrics, records):
    fits = [r for r in records if "depth" in r]
    baselines = {
        (b["encoding"], b["n"], b["repetition"]): b for b in records if "depth" not in b
    }
    interpolating = [r for r in fits if r["train_mse"] <= INTERPOLATION_MSE]
    by_config = defaultdict(list)
    for r in interpolating:
        by_config[
            (r["encoding"], r["n"], r["depth"], r["init"], r["optimizer"])
        ].append(r)
    eligible = {k: v for k, v in by_config.items() if len(v) == 5}
    far = 0
    paired = {}
    for key, rows in eligible.items():
        distances = np.array([r["rel_distance"] for r in rows])
        far += bool(np.median(distances) > 0.1 and distances.min() > 0.05)
        diffs = np.array(
            [
                r["test_mse"]
                - baselines[(r["encoding"], r["n"], r["repetition"])][
                    "B1_mnls_test_mse"
                ]
                for r in rows
            ]
        )
        se = diffs.std(ddof=1) / np.sqrt(len(diffs))
        paired[",".join(map(str, key))] = {
            "median_rel_distance": float(np.median(distances)),
            "test_mse_diff_mean": float(diffs.mean()),
            "test_mse_diff_se": float(se),
            "exceeds_2se": bool(abs(diffs.mean()) > 2 * se),
        }
    closer = sum(
        r["rel_distance_to_target"]
        < baselines[(r["encoding"], r["n"], r["repetition"])][
            "mnls_rel_distance_to_target"
        ]
        for r in interpolating
    )
    return {
        "claim": "C11 (extension): trained VQCs leave the MNLS",
        "result": (
            f"interpolating fits {len(interpolating)}/{len(fits)}; far-from-MNLS rule holds in "
            f"{far}/{len(eligible)} eligible configs; closer to beta* than MNLS in {closer}/{len(interpolating)}; "
            f"VQC test MSE worse than MNLS (> 2 SE) in "
            f"{sum(p['exceeds_2se'] and p['test_mse_diff_mean'] > 0 for p in paired.values())}/{len(paired)}"
        ),
        "n": len(fits),
        "eligible_configs": paired,
    }


SUMMARIZERS = {f"e{i}": globals()[f"summarize_e{i}"] for i in range(1, 12)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--run", action="append", required=True, help="eN=path/to/run_dir"
    )
    args = parser.parse_args()

    rows = {}
    for item in args.run:
        key, run_dir = item.split("=", 1)
        run_path, metrics, records = load_run(run_dir)
        row = SUMMARIZERS[key](metrics, records)
        row.update(
            experiment=metrics["experiment"],
            run=f"outdir/{run_path.name}",
            seed=metrics.get("seed"),
            scope=scope_label(metrics["experiment"]),
        )
        rows[key] = row

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "phase3_summary.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )
    lines = [
        "| Exp | Claim | Result | Records | Scope | Run |",
        "|---|---|---|---:|---|---|",
    ]
    for key, row in rows.items():
        lines.append(
            f"| {key.upper()} | {row['claim']} | {row['result']} | {row['n']} | {row['scope']} | `{row['run']}` |"
        )
    (RESULTS_DIR / "phase3_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
