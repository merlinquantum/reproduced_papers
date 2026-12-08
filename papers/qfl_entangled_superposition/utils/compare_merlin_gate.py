"""Compare the Phase 4 MerLin sweep with the gate-model sweep of the same candidates.

Pairs runs by candidate name and seed, applies the Phase 4 plan criteria
(sign of every predeclared comparison; |MerLin - gate| <= 0.05 for eSQFL L3
accuracy and L1 fidelity) and records per-run wall-clock time.

Usage::

    python utils/compare_merlin_gate.py <merlin_sweep_dir> <gate_sweep_dir> <out.json>
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate_sweep import get_metric, load_completed_runs  # noqa: E402


def f(values) -> str:
    return "/".join(f"{x:.3f}" for x in values)


if len(sys.argv) != 4:
    raise SystemExit(__doc__)
M = Path(sys.argv[1])
G = Path(sys.argv[2])
_, mr = load_completed_runs(M)
_, gr = load_completed_runs(G)
plan = json.load(open(M / "plan.json"))


def v(runs, c, p):
    return np.array([get_metric(runs[(c, s)], p) for s in range(5)])


out = {"candidates": {}, "comparisons": [], "tolerance_check": []}
print(
    "candidate | MerLin acc L1/L2/L3 | fid L1/L2 | ent L1/L2/L3 || gate S2c acc | fid"
)
for c in [x["name"] for x in plan["candidates"]]:
    row = {}
    for k, runs in (("merlin", mr), ("gate", gr)):
        row[k] = {
            "acc": [v(runs, c, f"final_test.accuracy[{i}]").mean() for i in range(3)],
            "acc_std": [
                v(runs, c, f"final_test.accuracy[{i}]").std(ddof=1) for i in range(3)
            ],
            "fid": [
                v(runs, c, f"final_test.fidelity_to_full[{i}]").mean() for i in range(2)
            ],
            "ent": [
                v(runs, c, f"final_test.entanglement_entropy[{i}]").mean()
                for i in range(3)
            ],
        }
    out["candidates"][c] = row
    m, g = row["merlin"], row["gate"]
    print(
        f"{c:26s} {f(m['acc'])} (L3 sd {m['acc_std'][2]:.3f}) | {f(m['fid'])} | {f(m['ent'])} || {f(g['acc'])} | {f(g['fid'])}"
    )
print("\nPredeclared comparisons (paired by seed): MerLin vs gate S2c")
for cmp in plan["comparisons"]:
    res = {}
    for k, runs in (("merlin", mr), ("gate", gr)):
        x, y = v(runs, cmp["a"], cmp["metric"]), v(runs, cmp["b"], cmp["metric"])
        d = x - y
        p = stats.ttest_rel(x, y).pvalue if np.ptp(d) > 0 else float("nan")
        res[k] = (float(d.mean()), float(p), int((d > 0).sum()))
    same = np.sign(res["merlin"][0]) == np.sign(res["gate"][0])
    out["comparisons"].append(
        {
            "name": cmp["name"],
            "metric": cmp["metric"],
            **{k: dict(zip(("diff", "p", "wins"), r)) for k, r in res.items()},
            "same_sign": bool(same),
        }
    )
    print(
        f"{cmp['name']:40s} merlin {res['merlin'][0]:+.3f} p={res['merlin'][1]:.2g} w={res['merlin'][2]} | gate {res['gate'][0]:+.3f} p={res['gate'][1]:.2g} w={res['gate'][2]} | same sign: {same}"
    )
print("\nTolerance |MerLin - gate| <= 0.05 (eSQFL, 17 dB):")
for a in ("0.1", "1", "10"):
    c = f"esqfl_snr17_a{a}"
    for metric in ("final_test.accuracy[-1]", "final_test.fidelity_to_full[0]"):
        x, y = v(mr, c, metric), v(gr, c, metric)
        d = x.mean() - y.mean()
        p = stats.ttest_rel(x, y).pvalue
        ok = abs(d) <= 0.05
        out["tolerance_check"].append(
            {
                "candidate": c,
                "metric": metric,
                "merlin": float(x.mean()),
                "gate": float(y.mean()),
                "diff": float(d),
                "p": float(p),
                "within_0.05": bool(ok),
            }
        )
        print(
            f"{c:22s} {metric:32s} merlin {x.mean():.3f} gate {y.mean():.3f} diff {d:+.3f} p={p:.2g} within: {ok}"
        )
secs = []
for rs in M.glob("runs/*/run_*/run_status.json"):
    s = json.load(open(rs))
    t0 = datetime.fromisoformat(s["started_at"].replace("Z", "+00:00"))
    t1 = datetime.fromisoformat(s["completed_at"].replace("Z", "+00:00"))
    secs.append((t1 - t0).total_seconds())
out["run_wall_clock_s"] = {
    "mean": float(np.mean(secs)),
    "min": float(np.min(secs)),
    "max": float(np.max(secs)),
    "n": len(secs),
}
print("\nper-run wall clock s:", out["run_wall_clock_s"])
Path(sys.argv[3]).write_text(json.dumps(out, indent=2))
