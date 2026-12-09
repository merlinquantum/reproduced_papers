"""Stability diagnostics for trained no-prior forecasters (undertraining checks U1-U3).

For each run directory, reads ``config_snapshot.json``, ``metrics.json`` and
``model_state.pt`` and reports, on the test split of that run's configuration:

* training: best validation one-step MSE, selected epoch, final learning rate;
* one-step error of the model on test pairs, next to two trivial predictors:
  persistence (``u_{t+1} = u_t``) and linear extrapolation (``2 u_t - u_{t-1}``);
* rollout: field MSE over steps 1-100 (from ``metrics.json``), and the RMS
  amplitude of 500-step rollouts from every test trajectory at steps
  1, 25, 50, 100 and 500, against the data RMS;
* the learned dynamics: spectral radius and largest singular value of the
  Koopman matrix K, and the spectral radius of the Jacobian of the full
  one-step map at the first frame of the first five test trajectories.

Predeclared flags (LOG.md, "Undertraining checks plan — 2026-12-08"):

* ``bounded``: mean rollout RMS at step 500 <= 2 x data RMS;
* ``beats_zero_field``: field MSE over steps 1-100 < zero-field MSE on the same
  test trajectories.

Writes ``<out>/e1_stability_checks.json``, ``.md`` and ``.png``.

Usage::

    python utils/analyze_e1_stability.py --run-dir <run> [--run-dir <run> ...] --out results
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

PAPER_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER_DIR))
sys.path.insert(0, str(PAPER_DIR.parents[1]))  # repository root: runtime_lib

from diagnose_e1_gap import load_model  # noqa: E402
from lib.data import load_ks_splits  # noqa: E402
from lib.metrics import autoregressive_rollout  # noqa: E402

RMS_STEPS = (1, 25, 50, 100, 500)
BOUND_FACTOR = 2.0
N_JACOBIAN_STATES = 5


def one_step_errors(model: torch.nn.Module, trajectories: np.ndarray) -> dict:
    """Model, persistence and linear-extrapolation one-step MSE over all test pairs."""
    frames = torch.as_tensor(trajectories, dtype=torch.float32)
    inputs = frames[:, 1:-1].reshape(-1, frames.shape[-1])
    targets = frames[:, 2:].reshape(-1, frames.shape[-1])
    previous = frames[:, :-2].reshape(-1, frames.shape[-1])
    with torch.no_grad():
        predictions = torch.cat(
            [model(chunk)[0] for chunk in torch.split(inputs, 4096)]
        )
    return {
        "model": float(torch.mean((predictions - targets) ** 2)),
        "persistence": float(torch.mean((inputs - targets) ** 2)),
        "linear_extrapolation": float(
            torch.mean((2 * inputs - previous - targets) ** 2)
        ),
    }


def rollout_rms(model: torch.nn.Module, trajectories: np.ndarray, horizon: int):
    """RMS amplitude per step of rollouts from every trajectory, shape (n_traj, horizon)."""
    curves = []
    for trajectory in trajectories:
        prediction = autoregressive_rollout(
            model, trajectory[0], horizon, torch.device("cpu")
        )
        curves.append(np.sqrt(np.mean(prediction**2, axis=1)))
    return np.array(curves)


def dynamics_spectra(model: torch.nn.Module, trajectories: np.ndarray) -> dict:
    """Spectral radius / largest singular value of K, and Jacobian spectral radii."""
    weight = model.koopman.weight.detach().double()
    jacobian_radii = []
    for trajectory in trajectories[:N_JACOBIAN_STATES]:
        state = torch.as_tensor(trajectory[0], dtype=torch.float32)
        jacobian = torch.autograd.functional.jacobian(
            lambda x: model(x.unsqueeze(0))[0].squeeze(0), state
        )
        jacobian_radii.append(
            float(torch.linalg.eigvals(jacobian.double()).abs().max())
        )
    return {
        "koopman_spectral_radius": float(torch.linalg.eigvals(weight).abs().max()),
        "koopman_max_singular_value": float(torch.linalg.svdvals(weight).max()),
        "jacobian_spectral_radius": jacobian_radii,
    }


def analyze_run(run_dir: Path, splits_cache: dict) -> tuple[str, dict, np.ndarray]:
    """All diagnostics of one run; returns its label, record and RMS curves."""
    cfg = json.loads((run_dir / "config_snapshot.json").read_text())
    metrics = json.loads((run_dir / "metrics.json").read_text())
    key = json.dumps(cfg["dataset"], sort_keys=True)
    if key not in splits_cache:
        splits_cache[key] = load_ks_splits(cfg)
    test = splits_cache[key].trajectories["test"]
    model = load_model(run_dir, cfg, test.shape[-1], torch.device("cpu"))
    horizon = int(cfg["evaluation"]["horizon"])
    rms = rollout_rms(model, test, horizon)
    data_rms = float(np.sqrt(np.mean(test[:, 1 : horizon + 1].astype(np.float64) ** 2)))
    zero_field = float(np.mean(test[:, 1:101].astype(np.float64) ** 2))
    history = metrics["training"]["history"]
    best_epoch = int(metrics["training"]["best_epoch"])
    mean_rms = rms.mean(axis=0)
    mse_first_100 = float(metrics["evaluation"]["test"]["mse_first_k"]["mean"])
    record = {
        "run_dir": str(run_dir),
        "settings": {
            "epochs": int(cfg["training"]["epochs"]),
            "scheduler_step": int(cfg["training"]["scheduler_step"]),
            "lambda_unitary": float(cfg["loss"]["lambda_unitary"]),
            "prior_kind": cfg["prior"]["kind"],
        },
        "training": {
            "best_val_one_step_mse": float(history[best_epoch - 1]["val_one_step_mse"]),
            "best_epoch": best_epoch,
            "final_lr": float(history[-1]["lr"]),
            "val_change_last_epoch": float(
                history[-1]["val_one_step_mse"] / history[-2]["val_one_step_mse"] - 1
            ),
            "train_seconds": float(metrics["training"]["train_seconds"]),
        },
        "one_step_test": one_step_errors(model, test),
        "rollout": {
            "mse_first_100": mse_first_100,
            "zero_field_mse_first_100": zero_field,
            "data_rms": data_rms,
            "mean_rms_at_step": {
                str(step): float(mean_rms[step - 1]) for step in RMS_STEPS
            },
            "fraction_bounded_at_500": float(
                np.mean(rms[:, -1] <= BOUND_FACTOR * data_rms)
            ),
        },
        "dynamics": dynamics_spectra(model, test),
    }
    record["flags"] = {
        "bounded": bool(mean_rms[-1] <= BOUND_FACTOR * data_rms),
        "beats_zero_field": bool(mse_first_100 < zero_field),
    }
    label = cfg.get("run", {}).get("candidate") or run_dir.name
    return f"{label}/seed{cfg['seed']}", record, rms


def to_markdown(report: dict) -> str:
    """Render the per-run records as one Markdown table plus the flags."""
    lines = [
        "# E1 undertraining checks: no-prior forecaster stability (seed 0, preliminary)",
        "",
        "| Run | Epochs / LR step / λ_unitary | Best val one-step MSE (epoch) | Test one-step: model / persistence / extrapolation | Field MSE 1-100 (zero field) | Mean RMS at steps 1 / 100 / 500 (data) | K spectral radius | Jacobian spectral radius | Bounded | Beats zero field |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for label, record in report["runs"].items():
        s, t, o, r, d = (
            record["settings"],
            record["training"],
            record["one_step_test"],
            record["rollout"],
            record["dynamics"],
        )
        rms = r["mean_rms_at_step"]
        lines.append(
            f"| {label} | {s['epochs']} / {s['scheduler_step']} / {s['lambda_unitary']:g} "
            f"| {t['best_val_one_step_mse']:.5f} ({t['best_epoch']}) "
            f"| {o['model']:.5f} / {o['persistence']:.5f} / {o['linear_extrapolation']:.5f} "
            f"| {r['mse_first_100']:.3g} ({r['zero_field_mse_first_100']:.2f}) "
            f"| {rms['1']:.2f} / {rms['100']:.3g} / {rms['500']:.3g} ({r['data_rms']:.2f}) "
            f"| {d['koopman_spectral_radius']:.3f} "
            f"| {min(d['jacobian_spectral_radius']):.2f}–{max(d['jacobian_spectral_radius']):.2f} "
            f"| {'yes' if record['flags']['bounded'] else 'no'} "
            f"| {'yes' if record['flags']['beats_zero_field'] else 'no'} |"
        )
    lines += [
        "",
        f"Bounded: mean rollout RMS at step 500 <= {BOUND_FACTOR:g} x data RMS. "
        "Beats zero field: field MSE over steps 1-100 below predicting zero on the same test trajectories.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    args = parser.parse_args()
    torch.set_grad_enabled(True)

    splits_cache: dict = {}
    report: dict = {"bound_factor": BOUND_FACTOR, "runs": {}}
    curves = {}
    for run_dir in args.run_dir:
        label, record, rms = analyze_run(run_dir, splits_cache)
        if label in report["runs"]:
            raise ValueError(f"Duplicate run label {label}")
        report["runs"][label] = record
        curves[label] = rms.mean(axis=0)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "e1_stability_checks.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    table = to_markdown(report)
    (args.out / "e1_stability_checks.md").write_text(table)

    fig, axis = plt.subplots(figsize=(8, 4.5))
    for label, curve in curves.items():
        axis.semilogy(np.arange(1, curve.size + 1), curve, label=label)
    data_rms = next(iter(report["runs"].values()))["rollout"]["data_rms"]
    axis.axhline(data_rms, color="k", ls=":", label="data RMS")
    axis.axhline(
        BOUND_FACTOR * data_rms,
        color="gray",
        ls="--",
        label=f"{BOUND_FACTOR:g} x data RMS (bound)",
    )
    axis.set(
        xlabel="rollout step",
        ylabel="mean RMS amplitude over test trajectories (log)",
        title="No-prior forecaster rollouts: undertraining checks (seed 0, preliminary)",
    )
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out / "e1_stability_checks.png", dpi=150)
    print(table)


if __name__ == "__main__":
    main()
