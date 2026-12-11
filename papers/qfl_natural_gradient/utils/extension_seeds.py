"""Extension analysis: MerLin FQNGD vs baselines and vs the classical MLP at n=15 seeds.

Pools ``final_merlin_e1`` + ``ext_merlin_e1_seeds`` and ``final_classical_e1`` +
``ext_classical_e1_seeds`` (seeds 0-14, paired), applies the Phase 5 frozen rules
(> 0.5 points or fewer updates, paired t p < 0.05/3), also reports seeds 5-14 alone,
and writes ``results/extension_merlin_seeds.json``.

Usage: ``python utils/extension_seeds.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

PROJECT_DIR = Path(__file__).resolve().parents[1]
SWEEPS = PROJECT_DIR / "outdir" / "sweeps"
ALPHA = 0.05 / 3
MARGIN = 0.5


def load(sweep_ids: list[str]) -> dict:
    """Return ``{optimizer: {seed: (test_accuracy_percent, steps_to_0.2)}}``."""
    out: dict = {}
    for sweep_id in sweep_ids:
        status = json.loads((SWEEPS / sweep_id / "sweep_status.json").read_text())
        if status["status"] != "COMPLETED":
            raise RuntimeError(f"{sweep_id} is {status['status']}")
        for run in status["runs"]:
            if run["status"] != "COMPLETED":
                raise RuntimeError(f"{run['run_id']} is {run['status']}")
            m = json.loads((SWEEPS / sweep_id / run["metrics_path"]).read_text())
            acc = 100.0 * m["final"]["test"]["accuracy"]
            if not np.isfinite(acc):
                raise RuntimeError(f"{run['run_id']} non-finite accuracy")
            seeds = out.setdefault(run["candidate"]["optimizer"], {})
            if run["seed"] in seeds:
                raise RuntimeError(f"duplicate seed {run['seed']}")
            seeds[run["seed"]] = (acc, m["steps_to_cost_target"]["0.2"])
    return out


def paired(a, b) -> dict:
    diff = np.asarray(a, float) - np.asarray(b, float)
    return {
        "n": int(diff.size),
        "mean_diff": float(diff.mean()),
        "std_diff": float(diff.std(ddof=1)),
        "paired_t_p": float(stats.ttest_rel(a, b).pvalue),
        "wilcoxon_p": float(stats.wilcoxon(a, b).pvalue),
    }


def analyse(merlin: dict, classical: dict, seeds: list[int]) -> dict:
    result: dict = {"seeds": seeds, "summary": {}, "fqngd_vs": {}}
    for name, data in (("merlin", merlin), ("classical", classical)):
        for opt, by_seed in data.items():
            acc = np.array([by_seed[s][0] for s in seeds])
            steps = [by_seed[s][1] for s in seeds]
            reached = [s for s in steps if s is not None]
            result["summary"][f"{name}/{opt}"] = {
                "test_accuracy_mean": float(acc.mean()),
                "test_accuracy_std": float(acc.std(ddof=1)),
                "seeds_reaching_0.2": len(reached),
                "median_updates_to_0.2": float(np.median(reached)) if reached else None,
            }
    fq = merlin["fqngd"]
    others = [("merlin/" + o, merlin[o]) for o in ("sgd", "adagrad", "adam")]
    others.append(("classical/adam", classical["adam"]))
    for label, base in others:
        acc = paired([fq[s][0] for s in seeds], [base[s][0] for s in seeds])
        acc["supported"] = acc["mean_diff"] > MARGIN and acc["paired_t_p"] < ALPHA
        both = [(fq[s][1], base[s][1]) for s in seeds]
        if all(f is not None and b is not None for f, b in both):
            conv = paired([f for f, _ in both], [b for _, b in both])
            conv["supported"] = conv["mean_diff"] < 0 and conv["paired_t_p"] < ALPHA
        else:
            fq_n = sum(f is not None for f, _ in both)
            base_n = sum(b is not None for _, b in both)
            conv = {
                "evaluable": False,
                "fqngd_seeds_reaching": fq_n,
                "baseline_seeds_reaching": base_n,
                "supported": fq_n == len(seeds) and base_n == 0,
            }
        result["fqngd_vs"][label] = {"accuracy": acc, "convergence": conv}
    return result


def main() -> None:
    merlin = load(["final_merlin_e1", "ext_merlin_e1_seeds"])
    classical = load(["final_classical_e1", "ext_classical_e1_seeds"])
    for data in (merlin, classical):
        for opt, by_seed in data.items():
            if sorted(by_seed) != list(range(15)):
                raise RuntimeError(f"{opt} does not have seeds 0-14")
    report = {
        "label": "extension, advantage evidence, simulated, E1 only",
        "pooled_0_14": analyse(merlin, classical, list(range(15))),
        "replication_5_14": analyse(merlin, classical, list(range(5, 15))),
    }
    path = PROJECT_DIR / "results" / "extension_merlin_seeds.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    for key in ("pooled_0_14", "replication_5_14"):
        print("==", key)
        for name, row in report[key]["summary"].items():
            print(
                f"  {name:18s} {row['test_accuracy_mean']:.2f} +/- {row['test_accuracy_std']:.2f}  reach {row['seeds_reaching_0.2']}  median {row['median_updates_to_0.2']}"
            )
        for label, r in report[key]["fqngd_vs"].items():
            a, c = r["accuracy"], r["convergence"]
            conv = (
                f"{c['mean_diff']:+.1f} upd p={c['paired_t_p']:.4f}"
                if "mean_diff" in c
                else f"fq {c['fqngd_seeds_reaching']} vs base {c['baseline_seeds_reaching']} reach"
            )
            print(
                f"  FQNGD vs {label:15s} acc {a['mean_diff']:+.2f} p={a['paired_t_p']:.4f} sup={a['supported']} | conv {conv} sup={c['supported']}"
            )


if __name__ == "__main__":
    main()
