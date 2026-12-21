"""Independently recheck Table I means and paired verdicts from per-run metrics.

Usage (from the paper folder)::

    python utils/recheck_paired.py > results/paired_recheck.txt

Reads each candidate run's own ``runs/*/metrics.json`` (not the sweep-level file used by
``report_statistics.py``), recomputes with numpy, and compares with
``results/statistics.json``.
"""

import glob
import json

import numpy as np

idx = json.load(open("results/sweep_index.json"))
stats = json.load(open("results/statistics.json"))["table1"]


def per_run(sweep):
    out = []
    for f in glob.glob(f"{sweep}/runs/*/metrics.json"):
        out += json.load(open(f))["records"]
    return out


bad = 0
n_checks = 0
for ds in ["ionosphere", "spambase", "mnist", "fashion_mnist"]:
    k = {
        r["repetition"]: 100 * r["test_accuracy"]
        for r in per_run(idx[f"table1_{ds}_original"])
        if r["n_photons"] == 5
    }
    base = {}
    for r in per_run(idx[f"table1_{ds}_classical"]):
        for name, v in r.items():
            if isinstance(v, dict) and "test_accuracy" in v:
                base.setdefault(name, {})[r["repetition"]] = 100 * v["test_accuracy"]
    km = np.mean(list(k.values()))
    n_checks += 1
    if abs(km - stats[ds]["quantum"]["mean"]) > 1e-9:
        bad += 1
        print("MEAN MISMATCH", ds)
    for name, b in base.items():
        d = np.array([k[r] - b[r] for r in sorted(k)])
        se = d.std(ddof=1) / np.sqrt(len(d))
        v = (
            "tie"
            if abs(d.mean()) <= 2 * se
            else ("photonic better" if d.mean() > 0 else "baseline better")
        )
        ref = stats[ds]["paired"][name]
        n_checks += 1
        ok = v == ref["verdict"] and abs(d.mean() - ref["mean_diff"]) < 1e-9
        bad += not ok
        print(
            f"{ds:14s} {name:14s} diff {d.mean():+.3f} 2SE {2 * se:.3f} {v:16s} {'OK' if ok else 'MISMATCH'}"
        )
print(f"{n_checks} checks, {bad} mismatches")
