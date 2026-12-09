"""Build the fair-comparison table from completed sweeps.

Reads merged sweep files (``results/sweep_<S>.json``, written by
``utils/merge_sweep_attempts.py``), the method configs they name and the
``metrics.json`` of every included run. Systems are grouped by the width of
the central layer; inside a group every system is compared, seed by seed,
with the paper's baseline of that group (the equal-width dense network) and
with MissForest. Groups are never merged into one ranking.

Decision rule, fixed before the sweeps: two systems are "not
separated" when the absolute mean paired difference of their per-seed AUC is
below twice its standard error.

Parameter counts are obtained by building each network from its config, so
they are the counts of the code that ran.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import statistics
import sys
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PAPER_DIR.parents[1]
# lib/__init__.py imports the shared runtime, which lives at the repository root.
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(PAPER_DIR))

from lib.models import build_regressor  # noqa: E402

ROLE_OF_CENTRAL = {
    "butterfly_qnn": "reproduced method (qubit Butterfly)",
    "dense": "paper baseline B1 (equal-width dense)",
    "givens_butterfly": "added control B2 (parameter-matched Givens Butterfly)",
    "none": "added control B3 (central layer removed)",
    "merlin_butterfly": "MerLin adaptation (photonic, not the paper's model)",
}
SCOPE_OF_CENTRAL = {
    "butterfly_qnn": "exact simulation, inferred protocol",
    "merlin_butterfly": "exact photonic simulation, 8 modes only, inferred protocol",
}
CLASSICAL_SCOPE = "inferred protocol"


def _load_sweep(path: Path) -> dict:
    """Read one merged sweep file and refuse anything but a complete sweep."""
    sweep = json.loads(path.read_text(encoding="utf-8"))
    if sweep["status"] != "COMPLETE":
        raise ValueError(f"{path} is a {sweep['status']} sweep")
    if sweep["observed_seeds"] != sweep["planned_seeds"]:
        raise ValueError(f"{path}: observed seeds differ from planned seeds")
    return sweep


def _seconds_per_fold(outdir: Path, sweep: dict, method: str) -> list[float]:
    """Collect the wall-clock seconds of one method over all runs and folds."""
    seconds = []
    for run_dir in sweep["run_of_seed"].values():
        metrics = json.loads(
            (outdir / run_dir / "metrics.json").read_text(encoding="utf-8")
        )
        seconds.extend(fold["methods"][method]["seconds"] for fold in metrics["folds"])
    return seconds


def _paired(values: list[float], reference: list[float]) -> dict:
    """Mean paired difference, its standard error and the separation flag."""
    differences = [value - base for value, base in zip(values, reference, strict=True)]
    mean = statistics.fmean(differences)
    standard_error = statistics.stdev(differences) / math.sqrt(len(differences))
    return {
        "mean": mean,
        "standard_error": standard_error,
        "separated": abs(mean) >= 2.0 * standard_error,
    }


def collect_systems(
    sweep_paths: list[Path], outdir: Path, n_input_features: int
) -> dict[str, dict]:
    """Gather every method of the given sweeps with its evidence.

    Parameters
    ----------
    sweep_paths : list[pathlib.Path]
        Merged sweep files.
    outdir : pathlib.Path
        The paper's ``outdir`` holding the run directories the sweeps name.
    n_input_features : int
        Input width of the network models (features other than the target).

    Returns
    -------
    dict[str, dict]
        Per method: group, role, scope, per-seed AUC, target RMSE, parameter
        counts and seconds per fold.

    Raises
    ------
    ValueError
        If a sweep is not complete, the sweeps disagree on seeds or code, a
        method shared between sweeps differs, or a metric is not finite.
    """
    systems: dict[str, dict] = {}
    seeds = None
    code = None
    for path in sweep_paths:
        sweep = _load_sweep(path)
        if seeds is None:
            seeds, code = sweep["planned_seeds"], sweep["code"]
        elif sweep["planned_seeds"] != seeds or sweep["code"] != code:
            raise ValueError(f"{path}: seeds or code differ from the first sweep")
        config = json.loads((PAPER_DIR / sweep["config"]).read_text(encoding="utf-8"))
        for method in config["methods"]:
            name = method["name"]
            entry = sweep["summary"]["methods"][name]
            aucs = entry["auc"]["per_seed"]
            if len(aucs) != len(seeds) or not all(math.isfinite(auc) for auc in aucs):
                raise ValueError(f"{path}: method {name!r} has invalid AUC values")
            if name in systems:
                if systems[name]["auc_per_seed"] != aucs:
                    raise ValueError(f"method {name!r} differs between sweeps ({path})")
                continue
            if method["type"] == "network":
                model_cfg = copy.deepcopy(method["model"])
                central = model_cfg["central"]
                if central == "butterfly_qnn":
                    # The training code sets the number of active layers; the
                    # trained model has all log2(n) Butterfly layers in both
                    # training strategies.
                    model_cfg["qnn"]["n_active_layers"] = int(
                        math.log2(model_cfg["central_width"])
                    )
                model = build_regressor(n_input_features, model_cfg)
                group = f"width {method['model']['central_width']}"
                role = ROLE_OF_CENTRAL[central]
                scope = SCOPE_OF_CENTRAL.get(central, CLASSICAL_SCOPE)
                central_parameters = model.central_parameter_count()
                total_parameters = sum(p.numel() for p in model.parameters())
                training = method["training"]["strategy"]
            else:
                group = "imputers"
                role = (
                    "no-missingness reference"
                    if method["type"] == "reference"
                    else "paper baseline B4 (classical imputer)"
                )
                scope = CLASSICAL_SCOPE
                central_parameters = total_parameters = training = None
            seconds = _seconds_per_fold(outdir, sweep, name)
            rmse = entry["target_rmse"]
            systems[name] = {
                "group": group,
                "role": role,
                "scope": scope,
                "training": training,
                "source": path.as_posix(),
                "expected_runs": len(seeds),
                "successful_runs": len(aucs),
                "auc_per_seed": aucs,
                "auc_mean": statistics.fmean(aucs),
                "auc_std": statistics.stdev(aucs),
                "auc_median": statistics.median(aucs),
                "target_rmse_mean": None if rmse is None else rmse["mean"],
                "central_parameters": central_parameters,
                "total_parameters": total_parameters,
                "seconds_per_fold_mean": statistics.fmean(seconds),
                "seconds_per_fold_max": max(seconds),
            }
    return systems


def add_paired_comparisons(systems: dict[str, dict]) -> None:
    """Add, in place, the paired comparisons inside each group.

    Every system is compared with MissForest. Network systems are also
    compared with the equal-width dense network of their group (the paper's
    baseline) and their across-seed standard deviation is divided by its.
    """
    missforest = systems["missforest"]["auc_per_seed"]
    for name, system in systems.items():
        system["vs_missforest"] = (
            None
            if name == "missforest"
            else _paired(system["auc_per_seed"], missforest)
        )
        system["vs_dense"] = None
        system["std_ratio_to_dense"] = None
        if system["group"].startswith("width "):
            dense_name = f"dense_{system['group'].split()[1]}"
            if name != dense_name:
                dense = systems[dense_name]
                system["vs_dense"] = _paired(
                    system["auc_per_seed"], dense["auc_per_seed"]
                )
                system["std_ratio_to_dense"] = system["auc_std"] / dense["auc_std"]


def to_markdown(systems: dict[str, dict]) -> str:
    """Render one Markdown table per group."""

    def paired(result: dict | None) -> str:
        if result is None:
            return "reference"
        flag = "separated" if result["separated"] else "not separated"
        return f"{result['mean']:+.4f} +/- {result['standard_error']:.4f} ({flag})"

    def optional(value, pattern: str) -> str:
        return "n/a" if value is None else pattern.format(value)

    lines = [
        "Provenance of every row: locally executed (cluster CPU). AUC: mean +/- "
        "sample std over seeds. Paired differences: mean +/- standard error; "
        '"separated" means |mean| >= 2 SE.',
        "",
    ]
    groups = sorted({system["group"] for system in systems.values()})
    for group in groups:
        lines += [
            f"### {group}",
            "",
            "| System | Role | Scope | Runs | AUC | Median | Target RMSE | Central / total parameters | Seconds per fold (mean / max) | Paired AUC diff vs dense (paper baseline) | Std ratio to dense | Paired AUC diff vs MissForest |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|",
        ]
        members = [
            (name, system)
            for name, system in systems.items()
            if system["group"] == group
        ]
        if group != "imputers":
            # MissForest is the base of every network model: show it in each group.
            members.append(("missforest", systems["missforest"]))
        for name, system in sorted(
            members, key=lambda item: item[1]["auc_mean"], reverse=True
        ):
            in_width_group = system["group"] == group and group != "imputers"
            lines.append(
                f"| `{name}` | {system['role']} | {system['scope']} | "
                f"{system['successful_runs']} / {system['expected_runs']} | "
                f"{system['auc_mean']:.4f} +/- {system['auc_std']:.4f} | "
                f"{system['auc_median']:.4f} | "
                f"{optional(system['target_rmse_mean'], '{:.3f}')} | "
                f"{optional(system['central_parameters'], '{}')} / "
                f"{optional(system['total_parameters'], '{}')} | "
                f"{system['seconds_per_fold_mean']:.1f} / "
                f"{system['seconds_per_fold_max']:.1f} | "
                f"{paired(system['vs_dense']) if in_width_group else 'n/a'} | "
                f"{optional(system['std_ratio_to_dense'], '{:.2f}')} | "
                f"{paired(system['vs_missforest'])} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweeps", nargs="+", type=Path, help="merged sweep files")
    parser.add_argument("--outdir", required=True, type=Path, help="the paper's outdir")
    parser.add_argument(
        "--n-input-features",
        required=True,
        type=int,
        help="input width of the network models",
    )
    parser.add_argument(
        "--output-prefix",
        required=True,
        type=Path,
        help="writes <prefix>.json and <prefix>.md",
    )
    args = parser.parse_args()
    systems = collect_systems(args.sweeps, args.outdir, args.n_input_features)
    add_paired_comparisons(systems)
    args.output_prefix.with_suffix(".json").write_text(
        json.dumps(
            {
                "sources": [path.as_posix() for path in args.sweeps],
                "n_input_features": args.n_input_features,
                "decision_rule": "separated when |mean paired difference| >= 2 SE",
                "systems": systems,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    markdown = to_markdown(systems)
    args.output_prefix.with_suffix(".md").write_text(markdown, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
