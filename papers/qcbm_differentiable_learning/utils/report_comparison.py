"""Phase 5 comparison tables from structured artifacts (no hand-computed aggregates).

Reads every ``metrics.json`` / ``run_status.json`` under ``--sweeps-root`` and applies the
decision rule frozen in the Phase 5 comparison plan: a difference of seed means is
*meaningful* only if it exceeds the larger seed standard deviation and the two-sided
Mann-Whitney U p-value is below 0.05; otherwise the pair is *not separated*.
Writes ``comparison.json``, ``comparison.md`` and ``fig9_comparison.png`` to ``--out-dir``.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402


def load_runs(
    sweeps_root: Path,
    sweep: str,
    candidate: str,
    expected_seeds: list[int] | None = None,
) -> list[dict]:
    """Metrics (plus elapsed seconds and run status) of the completed runs of one candidate."""
    runs = []
    for status_path in sorted(
        (sweeps_root / sweep).glob(f"runs/{candidate}_s*_a*/run_*/run_status.json")
    ):
        run_name = status_path.parents[1].name
        if run_name.rsplit("_s", 1)[0] != candidate:
            continue
        status = json.loads(status_path.read_text())
        if status["status"] != "COMPLETED":
            continue
        metrics = json.loads((status_path.parent / "metrics.json").read_text())
        started = datetime.fromisoformat(status["started_at"].replace("Z", "+00:00"))
        finished = datetime.fromisoformat(status["completed_at"].replace("Z", "+00:00"))
        metrics["elapsed_seconds"] = (finished - started).total_seconds()
        metrics["attempt"] = run_name.rsplit("_a", 1)[1]
        runs.append(metrics)
    seeds = sorted(m["seed"] for m in runs)
    if len(seeds) != len(set(seeds)):
        raise ValueError(f"{sweep}/{candidate}: duplicate seeds {seeds}")
    if expected_seeds is not None and seeds != expected_seeds:
        raise ValueError(
            f"{sweep}/{candidate}: seeds {seeds} != planned {expected_seeds}"
        )
    for metrics in runs:
        for value in metrics["final"].values():
            if not np.isfinite(value):
                raise ValueError(f"{sweep}/{candidate}: non-finite metric")
    return runs


def values(runs: list[dict], *path: str) -> np.ndarray:
    out = []
    for run in runs:
        item = run
        for key in path:
            item = item[key]
        out.append(item)
    return np.asarray(out, dtype=float)


def summarize(array: np.ndarray) -> dict:
    return {
        "n": int(array.size),
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if array.size > 1 else 0.0,
        "median": float(np.median(array)),
    }


def pairwise(a: np.ndarray, b: np.ndarray, higher_is_better: bool) -> dict:
    """Decision rule of the Phase 5 plan; ``a`` is the system the claim favours."""
    difference = float(a.mean() - b.mean())
    tolerance = float(max(a.std(ddof=1), b.std(ddof=1)))
    p_value = float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
    meaningful = abs(difference) > tolerance and p_value < 0.05
    if not meaningful:
        verdict = "not separated"
    elif (difference > 0) == higher_is_better:
        verdict = "first better (meaningful)"
    else:
        verdict = "second better (meaningful)"
    return {
        "difference_of_means": difference,
        "tolerance_max_std": tolerance,
        "mann_whitney_p": p_value,
        "verdict": verdict,
    }


def row(
    system: str, role: str, scope: str, runs: list[dict], metric: str, parameters
) -> dict:
    primary = values(runs, "final", metric)
    return {
        "system": system,
        "role": role,
        "scope": scope,
        "runs": len(runs),
        "metric": metric,
        "primary": summarize(primary),
        "valid_rate": summarize(values(runs, "final", "valid_rate"))
        if "valid_rate" in runs[0]["final"]
        else None,
        "kl_target_to_model": summarize(values(runs, "final", "kl_target_to_model")),
        "total_variation": summarize(values(runs, "final", "total_variation")),
        "parameters": parameters,
        "elapsed_seconds_mean": float(np.mean([r["elapsed_seconds"] for r in runs])),
        "attempts": sorted({r["attempt"] for r in runs}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweeps-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.sweeps_root
    seeds5, seeds10 = list(range(5)), list(range(10))
    report: dict = {"tables": {}, "pairwise": {}}

    # ---- Expressivity, 3x3 BAS (metric: MMD to target; lower is better) ----
    s1c = {
        name: load_runs(root, "s1c_adam_exact_lr", name, seeds10)
        for name in ("adam_exact_lr0.01", "adam_exact_lr0.03", "adam_exact_lr0.1")
    }
    tuned_adam_name = min(
        s1c, key=lambda n: values(s1c[n], "final", "mmd_to_target").mean()
    )
    bas = {
        "qcbm_lbfgsb": load_runs(root, "s1_e2_bas_original", "lbfgsb_exact", seeds5),
        "qcbm_adam_tuned": s1c[tuned_adam_name],
        "merlin_lbfgsb": load_runs(
            root, "p4r_m1_bas_dual_rail", "lbfgsb_exact", seeds5
        ),
        "rbm_h27": load_runs(root, "p5_e9_bas", "rbm_h27", seeds5),
        "rbm_h30": load_runs(root, "p5_e9_bas", "rbm_h30", seeds5),
        "marginal": load_runs(
            root, "p5_e9_bas_analytic", "independent_marginal", seeds5
        ),
        "uniform": load_runs(root, "p5_e9_bas_analytic", "uniform", seeds5),
    }
    meta = {
        "qcbm_lbfgsb": (
            "QCBM d=10, L-BFGS-B exact (S1)",
            "paper method (reproduction)",
            "paper-accurate, 5 seeds",
        ),
        "qcbm_adam_tuned": (
            f"QCBM d=10, Adam exact, {tuned_adam_name} (S1c, lowest mean MMD of 3 rates)",
            "paper method (reproduction)",
            "paper-accurate, 10 seeds",
        ),
        "merlin_lbfgsb": (
            "MerLin dual-rail, L-BFGS-B exact (m1)",
            "adaptation",
            "reduced-scope, simulator, 5 seeds",
        ),
        "rbm_h27": (
            "RBM 27 hidden, tuned",
            "fair classical baseline (qubit match)",
            "additional baseline, 5 seeds",
        ),
        "rbm_h30": (
            "RBM 30 hidden, tuned",
            "fair classical baseline (MerLin match)",
            "additional baseline, 5 seeds",
        ),
        "marginal": (
            "independent marginals",
            "classical floor",
            "additional baseline, 5 seeds",
        ),
        "uniform": (
            "uniform sampler",
            "classical floor",
            "additional baseline, 5 seeds",
        ),
    }
    report["tables"]["bas"] = [
        row(*meta[k], runs, "mmd_to_target", runs[0].get("num_parameters"))
        for k, runs in bas.items()
    ]
    report["tuned_adam_bas"] = tuned_adam_name
    for label, first, second in (
        ("qcbm_lbfgsb_vs_rbm_h27", "qcbm_lbfgsb", "rbm_h27"),
        ("qcbm_adam_tuned_vs_rbm_h27", "qcbm_adam_tuned", "rbm_h27"),
        ("merlin_lbfgsb_vs_rbm_h30", "merlin_lbfgsb", "rbm_h30"),
        ("merlin_lbfgsb_vs_qcbm_lbfgsb", "merlin_lbfgsb", "qcbm_lbfgsb"),
    ):
        report["pairwise"][f"bas_mmd:{label}"] = pairwise(
            values(bas[first], "final", "mmd_to_target"),
            values(bas[second], "final", "mmd_to_target"),
            False,
        )
        report["pairwise"][f"bas_valid_rate:{label}"] = pairwise(
            values(bas[first], "final", "valid_rate"),
            values(bas[second], "final", "valid_rate"),
            True,
        )

    # ---- Expressivity, Gaussian mixture (primary: MMD to the test set) ----
    mix = {
        "qcbm_adam": load_runs(root, "s4_e5_gaussian_mixture_lr", "lr_0.01", seeds5),
        "merlin": load_runs(
            root, "p4r_m3_gaussian_mixture_dual_rail", "lr_0.01", seeds5
        ),
        "rbm_h27": load_runs(root, "p5_e9_mixture", "rbm_h27", seeds5),
        "rbm_h34": load_runs(root, "p5_e9_mixture", "rbm_h34", seeds5),
        "marginal": load_runs(
            root, "p5_e9_mixture_analytic", "independent_marginal", seeds5
        ),
        "uniform": load_runs(root, "p5_e9_mixture_analytic", "uniform", seeds5),
    }
    meta_mix = {
        "qcbm_adam": (
            "QCBM d=10, Adam lr 0.01, N=20000 (S4)",
            "paper method (reproduction)",
            "paper-accurate, 5 seeds",
        ),
        "merlin": (
            "MerLin dual-rail, Adam lr 0.01, N=20000 (m3)",
            "adaptation",
            "reduced-scope, simulator, 5 seeds",
        ),
        "rbm_h27": (
            "RBM 27 hidden, tuned",
            "fair classical baseline (qubit match, 307 vs 310)",
            "additional baseline, 5 seeds",
        ),
        "rbm_h34": (
            "RBM 34 hidden, tuned",
            "fair classical baseline (MerLin match, 384 vs 380)",
            "additional baseline, 5 seeds",
        ),
        "marginal": (
            "independent marginals",
            "classical floor",
            "additional baseline, 5 seeds",
        ),
        "uniform": (
            "uniform sampler",
            "classical floor",
            "additional baseline, 5 seeds",
        ),
    }
    report["tables"]["mixture"] = [
        row(*meta_mix[k], runs, "mmd_to_test", runs[0].get("num_parameters"))
        for k, runs in mix.items()
    ]
    for label, first, second in (
        ("qcbm_vs_rbm_h27", "qcbm_adam", "rbm_h27"),
        ("merlin_vs_rbm_h34", "merlin", "rbm_h34"),
        ("merlin_vs_qcbm", "merlin", "qcbm_adam"),
    ):
        report["pairwise"][f"mixture_test_mmd:{label}"] = pairwise(
            values(mix[first], "final", "mmd_to_test"),
            values(mix[second], "final", "mmd_to_test"),
            False,
        )

    # ---- C4: tuned Adam vs tuned CMA-ES at matched measurement budget ----
    c4 = {
        f"{opt}_n{batch}": load_runs(root, "p5_c4_final", f"{opt}_n{batch}", seeds5)
        for opt in ("adam", "cmaes")
        for batch in (2000, 20000)
    }
    spsa = {
        f"spsa_n{batch}": load_runs(root, "p5_spsa_partial", f"spsa_n{batch}", seeds5)
        for batch in (2000, 20000)
    }
    report["tables"]["c4"] = []
    for name, runs in {**c4, **spsa}.items():
        entry = row(
            name,
            "partial arm (10% budget), characterization"
            if name.startswith("spsa")
            else "matched-budget tuned optimizer",
            "paper-accurate settings, tuned, 5 seeds"
            if not name.startswith("spsa")
            else "partial",
            runs,
            "mmd_to_target",
            runs[0]["num_parameters"],
        )
        entry["total_measurements_mean"] = float(
            values(runs, "total_measurements").mean()
        )
        report["tables"]["c4"].append(entry)
    for batch in (2000, 20000):
        report["pairwise"][f"c4_mmd_N{batch}:adam_vs_cmaes"] = pairwise(
            values(c4[f"adam_n{batch}"], "final", "mmd_to_target"),
            values(c4[f"cmaes_n{batch}"], "final", "mmd_to_target"),
            False,
        )
        report["pairwise"][f"c4_valid_rate_N{batch}:adam_vs_cmaes"] = pairwise(
            values(c4[f"adam_n{batch}"], "final", "valid_rate"),
            values(c4[f"cmaes_n{batch}"], "final", "valid_rate"),
            True,
        )

    # ---- C9: entangler layout ----
    c9 = {
        name: load_runs(root, "p5_c9_entangler", name, seeds10)
        for name in ("chow_liu", "random_tree", "nearest_neighbor")
    }
    report["tables"]["c9"] = [
        row(
            name,
            "entangler layout",
            "paper-accurate settings, 10 seeds",
            runs,
            "mmd_to_target",
            runs[0]["num_parameters"],
        )
        for name, runs in c9.items()
    ]
    for other in ("random_tree", "nearest_neighbor"):
        report["pairwise"][f"c9_mmd:chow_liu_vs_{other}"] = pairwise(
            values(c9["chow_liu"], "final", "mmd_to_target"),
            values(c9[other], "final", "mmd_to_target"),
            False,
        )
        report["pairwise"][f"c9_valid_rate:chow_liu_vs_{other}"] = pairwise(
            values(c9["chow_liu"], "final", "valid_rate"),
            values(c9[other], "final", "valid_rate"),
            True,
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "comparison.json").write_text(json.dumps(report, indent=2))

    lines = [
        "# Phase 5 comparison (generated by utils/report_comparison.py)",
        "",
        "Decision rule: meaningful only if |difference of means| > larger seed std and Mann-Whitney p < 0.05.",
        "",
    ]
    for key, title in (
        ("bas", "3x3 BAS, primary metric MMD to target (lower is better)"),
        (
            "mixture",
            "Gaussian mixture, primary metric MMD to test set (lower is better)",
        ),
        ("c4", "C4 matched measurement budget, BAS, MMD to target"),
        ("c9", "C9 entangler layout, BAS, L-BFGS-B exact, MMD to target"),
    ):
        lines += [
            f"## {title}",
            "",
            "| system | role | scope | runs | parameters | primary mean ± std | median | valid rate mean ± std | mean elapsed s | attempts |",
            "|---|---|---|---:|---:|---|---:|---|---:|---|",
        ]
        for entry in report["tables"][key]:
            vr = entry["valid_rate"]
            lines.append(
                f"| {entry['system']} | {entry['role']} | {entry['scope']} | {entry['runs']} | {entry['parameters']} | "
                f"{entry['primary']['mean']:.3e} ± {entry['primary']['std']:.1e} | {entry['primary']['median']:.2e} | "
                + (f"{vr['mean']:.3f} ± {vr['std']:.3f}" if vr else "n/a")
                + f" | {entry['elapsed_seconds_mean']:.1f} | {','.join(entry['attempts'])} |"
            )
        lines.append("")
    lines += [
        "## Pairwise comparisons (decision rule)",
        "",
        "| comparison | difference of means (first - second) | tolerance | Mann-Whitney p | verdict |",
        "|---|---:|---:|---:|---|",
    ]
    for name, res in report["pairwise"].items():
        lines.append(
            f"| {name} | {res['difference_of_means']:+.3e} | {res['tolerance_max_std']:.2e} | {res['mann_whitney_p']:.3f} | {res['verdict']} |"
        )
    lines += [
        "",
        "Elapsed seconds are run start to completion with 4 runs in parallel on one CPU machine (Apple M3); compare only within a sweep. L-BFGS-B, RBM and analytic runs are not matched in implementation maturity to Adam or CMA-ES runs.",
    ]
    (args.out_dir / "comparison.md").write_text("\n".join(lines) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in (
        (axes[0], "bas", "BAS: MMD to target"),
        (axes[1], "mixture", "Mixture: MMD to test"),
    ):
        entries = report["tables"][key]
        ax.bar(
            range(len(entries)),
            [e["primary"]["mean"] for e in entries],
            yerr=[e["primary"]["std"] for e in entries],
            capsize=3,
            color=[
                "C0"
                if "QCBM" in e["system"]
                else "C1"
                if "MerLin" in e["system"]
                else "C2"
                for e in entries
            ],
        )
        ax.set_yscale("log")
        ax.set_xticks(
            range(len(entries)),
            [e["system"][:22] for e in entries],
            rotation=60,
            ha="right",
            fontsize=6,
        )
        ax.set_title(title, fontsize=9)
    fig.text(
        0.01,
        -0.02,
        "blue: paper method; orange: MerLin adaptation (simulator); green: classical baselines. Different objectives (MMD vs likelihood); equal parameter counts within 5%.",
        fontsize=6,
        color="gray",
    )
    fig.savefig(args.out_dir / "fig9_comparison.png", dpi=150, bbox_inches="tight")
    print(f"tuned Adam (BAS): {tuned_adam_name}")


if __name__ == "__main__":
    main()
