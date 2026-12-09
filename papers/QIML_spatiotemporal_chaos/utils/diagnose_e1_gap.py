"""Gap diagnostics for E1 from saved sweep checkpoints (no training).

For every run directory given, reloads ``config_snapshot.json`` and
``model_state.pt`` and measures:

1. **Known-answer metric check** (once): the metric code scored on truth vs
   truth (must be 0), plus persistence and zero-field (climatology) references.
2. **Train vs test rollouts**: per-step field MSE and RMS amplitude over the
   500-step horizon on ``--n-traj`` train and test trajectories, separating an
   autoregressive-stability failure (both blow up) from over-fitting (only test).
3. **Prior pull at the checkpoint**: gradient norms, on one training batch, of
   the prediction loss and of the λ-weighted KL and "MMD" terms, for both the
   released ``code`` loss and the paper-text ``fixed`` loss. The prior is the
   run's own (A1/A2/A5) or, for A0, the empirical train histogram.

Writes ``<out>/e1_gap_diagnostics.json`` and ``<out>/e1_gap_error_growth.png``.

Usage::

    python utils/diagnose_e1_gap.py --run-dir <run> [--run-dir <run> ...] --out results
"""

from __future__ import annotations

import argparse
import copy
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

from lib.data import build_dataloader, load_ks_splits  # noqa: E402
from lib.metrics import autoregressive_rollout, trajectory_metrics  # noqa: E402
from lib.models import KoopmanAE1D  # noqa: E402
from lib.prior_losses import prior_terms  # noqa: E402
from lib.priors import make_value_binning  # noqa: E402


def load_model(run_dir: Path, cfg: dict, n_space: int, device: torch.device):
    """Rebuild the predictor and load its best-validation weights."""
    model = KoopmanAE1D(
        n_space,
        int(cfg["model"]["hidden"]),
        int(cfg["model"]["latent"]),
        torch.Generator().manual_seed(int(cfg["seed"])),
        float(cfg["model"]["init_scale"]),
    )
    state = torch.load(run_dir / "model_state.pt", map_location="cpu")
    model.load_state_dict(state)
    return model.to(device).eval()


def rollout_curves(model, trajectories, n_traj, horizon, device) -> dict:
    """Per-step MSE and RMS amplitude, averaged over the first ``n_traj`` trajectories."""
    mse, rms = [], []
    for index in range(min(n_traj, trajectories.shape[0])):
        truth = trajectories[index, 1 : horizon + 1].astype(np.float64)
        prediction = autoregressive_rollout(
            model, trajectories[index, 0], horizon, device
        )
        mse.append(np.mean((prediction - truth) ** 2, axis=1))
        rms.append(np.sqrt(np.mean(prediction**2, axis=1)))
    mse, rms = np.array(mse), np.array(rms)
    return {
        "mse_per_step": mse.mean(axis=0).tolist(),
        "rms_per_step": rms.mean(axis=0).tolist(),
        "mse_first_100": float(mse[:, :100].mean()),
        "mse_step_1": float(mse[:, 0].mean()),
    }


def gradient_norm(term: torch.Tensor, params: list) -> float:
    grads = torch.autograd.grad(term, params, allow_unused=True, retain_graph=False)
    return float(sum(g.pow(2).sum() for g in grads if g is not None) ** 0.5)


def prior_pull(model, cfg, splits, run_dir, device, soft_hist_max_values) -> dict:
    """Gradient norms of the prediction loss and λ-weighted prior terms (code and fixed).

    ``soft_hist_max_values`` overrides the run's setting so that runs saved before
    the option existed and runs trained with subsampling are measured the same way.
    """
    train_values = splits.trajectories["train"][
        :, : int(cfg["dataset"]["train_window"]) + 1
    ]
    binning = make_value_binning(train_values, int(cfg["prior"]["n_bins"]))
    prior_path = run_dir / "prior.npy"
    if prior_path.exists():
        prior_np, prior_source = np.load(prior_path), "run prior"
    else:
        prior_np, prior_source = (
            binning.histogram(train_values),
            "empirical train histogram (A0 run)",
        )
    prior = torch.as_tensor(prior_np, dtype=torch.float32, device=device)
    centers = torch.as_tensor(binning.centers, dtype=torch.float32, device=device)
    loader_cfg = copy.deepcopy(cfg)
    inputs, targets = next(iter(build_dataloader(loader_cfg, "train", splits)))
    inputs, targets = inputs.to(device), targets.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    model.train()
    result = {"prior_source": prior_source}
    prediction, _ = model(inputs)
    result["grad_pred_loss"] = gradient_norm(
        torch.sum((prediction - targets) ** 2), params
    )
    for variant in ("code", "fixed"):
        loss_cfg = dict(
            cfg["loss"],
            prior_variant=variant,
            detach_prior_input=False,
            soft_hist_max_values=soft_hist_max_values,
        )
        values = prior_terms(model, inputs, prior, centers, loss_cfg)
        result[variant] = {
            "kl": float(values["kl"]),
            "mmd": float(values["mmd"]),
            "grad_lambda_kl": float(loss_cfg["lambda_kl"])
            * gradient_norm(values["kl"], params),
        }
        values = prior_terms(model, inputs, prior, centers, loss_cfg)
        result[variant]["grad_lambda_mmd"] = float(
            loss_cfg["lambda_mmd"]
        ) * gradient_norm(values["mmd"], params)
        result[variant]["ratio_prior_to_pred"] = (
            result[variant]["grad_lambda_kl"] + result[variant]["grad_lambda_mmd"]
        ) / result["grad_pred_loss"]
    model.eval()
    return result


def references(splits, cfg, horizon, n_traj) -> dict:
    """Known-answer metric check plus persistence and zero-field references (test split)."""
    eval_cfg = cfg["evaluation"]
    edges = np.linspace(*eval_cfg["pdf_range"], int(eval_cfg["pdf_bins"]) + 1)
    test = splits.trajectories["test"]
    self_scores, persistence, zero = [], [], []
    for index in range(min(n_traj, test.shape[0])):
        truth = test[index, 1 : horizon + 1].astype(np.float64)
        self_scores.append(trajectory_metrics(truth, truth, eval_cfg, edges))
        persistence.append(
            np.mean((test[index, 0].astype(np.float64) - truth) ** 2, axis=1)
        )
        zero.append(np.mean(truth**2, axis=1))
    worst_self = {
        key: max(abs(s[key]) for s in self_scores)
        for key in self_scores[0]
        if key not in ("diverged",)
    }
    return {
        "truth_vs_truth_max_abs": worst_self,
        "persistence_mse_per_step": np.mean(persistence, axis=0).tolist(),
        "persistence_mse_first_100": float(np.mean(np.array(persistence)[:, :100])),
        "zero_field_mse_first_100": float(np.mean(np.array(zero)[:, :100])),
        "data_rms": float(
            np.sqrt(np.mean(test[:n_traj, 1 : horizon + 1].astype(np.float64) ** 2))
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-traj", type=int, default=10)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--soft-hist-max-values",
        type=int,
        default=None,
        help="Subsample size for the fixed-variant soft histogram (default: all values)",
    )
    args = parser.parse_args()
    device = torch.device(args.device)

    splits_cache: dict[str, object] = {}
    report: dict = {"runs": {}}
    for run_dir in args.run_dir:
        cfg = json.loads((run_dir / "config_snapshot.json").read_text())
        key = json.dumps(cfg["dataset"], sort_keys=True)
        if key not in splits_cache:
            splits_cache[key] = load_ks_splits(cfg)
        splits = splits_cache[key]
        horizon = int(cfg["evaluation"]["horizon"])
        if "references" not in report:
            report["references"] = references(splits, cfg, horizon, args.n_traj)
        model = load_model(run_dir, cfg, splits.trajectories["train"].shape[-1], device)
        label = f"{cfg['run']['candidate']}/seed{cfg['seed']}"
        entry = {"run_dir": str(run_dir)}
        for split in ("train", "test"):
            entry[split] = rollout_curves(
                model, splits.trajectories[split], args.n_traj, horizon, device
            )
        entry["prior_pull"] = prior_pull(
            model, cfg, splits, run_dir, device, args.soft_hist_max_values
        )
        report["runs"][label] = entry
        print(
            f"{label}: train mse100={entry['train']['mse_first_100']:.3f} "
            f"test mse100={entry['test']['mse_first_100']:.3f} "
            f"rms@500 train={entry['train']['rms_per_step'][-1]:.1f} "
            f"test={entry['test']['rms_per_step'][-1]:.1f} | "
            f"pull code={entry['prior_pull']['code']['ratio_prior_to_pred']:.3e} "
            f"fixed={entry['prior_pull']['fixed']['ratio_prior_to_pred']:.3e}"
        )

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "e1_gap_diagnostics.json").write_text(json.dumps(report, indent=2))

    refs = report["references"]
    fig, (ax_mse, ax_rms) = plt.subplots(1, 2, figsize=(13, 4.6))
    steps = np.arange(1, len(refs["persistence_mse_per_step"]) + 1)
    ax_mse.semilogy(
        steps,
        refs["persistence_mse_per_step"],
        color="#777777",
        lw=2,
        label="persistence",
    )
    ax_mse.axhline(
        refs["data_rms"] ** 2,
        color="#777777",
        ls=":",
        label="zero field (≈ climatology)",
    )
    ax_rms.axhline(refs["data_rms"], color="#777777", ls=":", label="data RMS")
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for index, (label, entry) in enumerate(report["runs"].items()):
        color = colors[index % len(colors)]
        for split, style in (("test", "-"), ("train", "--")):
            ax_mse.semilogy(
                steps,
                entry[split]["mse_per_step"],
                color=color,
                ls=style,
                label=f"{label} {split}",
            )
            ax_rms.semilogy(steps, entry[split]["rms_per_step"], color=color, ls=style)
    ax_mse.set(
        xlabel="rollout step",
        ylabel="field MSE",
        title="Error growth (mean over trajectories)",
    )
    ax_rms.set(
        xlabel="rollout step",
        ylabel="RMS of predicted field",
        title="Amplitude of predicted field",
    )
    ax_mse.legend(fontsize=6, ncol=2)
    ax_rms.legend(fontsize=7)
    for axis in (ax_mse, ax_rms):
        axis.grid(alpha=0.3, which="both")
    fig.suptitle(
        f"E1 gap diagnostics · {args.n_traj} train and test trajectories per run · partial · reduced-scope"
    )
    fig.tight_layout()
    fig.savefig(args.out / "e1_gap_error_growth.png", dpi=150, bbox_inches="tight")
    print(
        json.dumps(
            {k: v for k, v in refs.items() if not k.endswith("per_step")}, indent=1
        )
    )


if __name__ == "__main__":
    main()
