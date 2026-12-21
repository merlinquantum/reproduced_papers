"""Runner for the MOLGAN-QRL reproduction.

Faithful port of the training loop of the paper's official code
(https://github.com/Ihebhergli22/MolGAN-QRL, molgan/solver_gan.py and
molgan_qrl/solver_qgan.py), adapted to the repository runtime:
``train_and_evaluate(cfg, run_dir)`` with structured run artifacts.

``cfg["framework"]`` selects the reward network exactly as the two official
solvers do:
- ``molgan``     : V is a classical RGCN (Discriminator), the paper baseline;
- ``molgan_qrl`` : V is a hybrid quantum + Linear reward module.
  ``cfg["reward_backend"]`` selects its substrate: ``"pennylane"`` (default,
  the native 9-qubit VQC of the released code) or ``"merlin"`` (the Phase 4
  photonic adaptation; see ``lib/vqc_merlin.py``).
  ``cfg["vqc_trainable"]`` switches between the released code's detached
  semantics and the paper's described trained-VQC semantics.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from lib import experiment_logging as el
from lib.data import build_dataloader, paper_data_dir
from lib.models import Discriminator, Generator, gradient_penalty_fn, postprocess
from lib.random_projection import RandomProjectionReward
from lib.reward import all_scores, nvu_count
from lib.reward import reward as chemistry_reward
from lib.vqc import HybridModel
from lib.vqc_merlin import MerLinRewardModel

logger = logging.getLogger(__name__)


def _label2onehot(labels, dim, device):
    out = torch.zeros(list(labels.size()) + [dim]).to(device)
    out.scatter_(len(out.size()) - 1, labels.unsqueeze(-1), 1.0)
    return out


def _get_gen_mols(data, n_hat, e_hat, method):
    (edges_hard, nodes_hard) = postprocess((e_hat, n_hat), method)
    edges_hard, nodes_hard = torch.max(edges_hard, -1)[1], torch.max(nodes_hard, -1)[1]
    mols = [
        data.matrices2mol(n_.data.cpu().numpy(), e_.data.cpu().numpy(), strict=True)
        for e_, n_ in zip(edges_hard, nodes_hard)
    ]
    return mols


def _get_reward(data, n_hat, e_hat, method, metric, data_root, device):
    (edges_hard, nodes_hard) = postprocess((e_hat, n_hat), method)
    edges_hard, nodes_hard = torch.max(edges_hard, -1)[1], torch.max(nodes_hard, -1)[1]
    mols = [
        data.matrices2mol(n_.data.cpu().numpy(), e_.data.cpu().numpy(), strict=True)
        for e_, n_ in zip(edges_hard, nodes_hard)
    ]
    r = chemistry_reward(mols, data, metric, data_root)
    return torch.from_numpy(r).to(device).float()


def train_and_evaluate(cfg, run_dir):
    """Train one MolGAN / MolGAN-QRL configuration and evaluate the generator.

    Parameters
    ----------
    cfg : dict
        Resolved configuration (defaults + config overlays + CLI flags).
    run_dir : str or Path
        Timestamped run directory created by the shared runtime.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    el.configure_logging(run_dir / "run.log")
    module_logger = logger

    run_id = run_dir.name
    seed = cfg.get("seed")
    framework = cfg.get("framework", "molgan")
    if framework not in ("molgan", "molgan_qrl"):
        raise ValueError(
            f"Unknown framework: {framework!r}; use 'molgan' or 'molgan_qrl'"
        )
    reward_backend = cfg.get("reward_backend", "pennylane")
    if reward_backend not in ("pennylane", "merlin", "classical_random"):
        raise ValueError(
            f"Unknown reward_backend: {reward_backend!r}; use 'pennylane', 'merlin', "
            "or 'classical_random'"
        )

    status = {
        "schema_version": "1.0",
        "run_id": run_id,
        "sweep_id": cfg.get("sweep_id"),
        "candidate": cfg.get("candidate", framework),
        "seed": seed,
        "repetition": cfg.get("repetition"),
        "status": "RUNNING",
        "started_at": el.utc_now(),
        "code": el.git_state(Path(__file__).resolve().parents[3]),
        "dataset": {
            "name": cfg.get("mol_data"),
            "splits": "80/10/10 (as shipped in the sparse dataset)",
            "preprocessing": "official SparseMolecularDataset",
            "subset": cfg.get("data_subset", 1.0),
        },
        "selection": {
            "name": "nvu",
            "direction": "maximize",
            "split": "generated-samples",
            "checkpoint": "final",
        },
        "log_path": "run.log",
        "config_path": "config_snapshot.json",
        "metrics_path": "metrics.json",
        "error": None,
    }
    el.write_json(run_dir / "config_snapshot.json", cfg)
    el.write_json(run_dir / "run_status.json", status)
    module_logger.info(
        "RUN_STARTED | run_id=%s | framework=%s | seed=%s | candidate=%s",
        run_id,
        framework,
        seed,
        status["candidate"],
    )

    try:
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)

        device = torch.device(
            cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        module_logger.info("DEVICE | %s", device)

        data_root = paper_data_dir(cfg)
        data = build_dataloader(cfg, split="train")

        z_dim = cfg.get("z_dim", 8)
        g_conv_dim = cfg.get("g_conv_dim", [128, 256, 512])
        d_conv_dim = cfg.get("d_conv_dim", [[128, 64], 128, [128, 64]])
        dropout = cfg.get("dropout", 0.0)
        m_dim = data.atom_num_types
        b_dim = data.bond_num_types

        G = Generator(g_conv_dim, z_dim, data.vertexes, b_dim, m_dim, dropout).to(
            device
        )
        D = Discriminator(d_conv_dim, m_dim, b_dim - 1, dropout_rate=dropout).to(device)
        if framework == "molgan_qrl":
            if reward_backend == "merlin":
                # Phase 4 photonic adaptation: same role, photonic substrate.
                V = MerLinRewardModel(
                    trainable=bool(cfg.get("vqc_trainable", False))
                ).to(device)
            elif reward_backend == "classical_random":
                # Phase 5 mechanism control: parameter-matched classical
                # random projection, same input and readout contract.
                V = RandomProjectionReward().to(device)
            else:
                V = HybridModel(trainable=bool(cfg.get("vqc_trainable", False))).to(
                    device
                )
        else:
            V = Discriminator(d_conv_dim, m_dim, b_dim - 1, dropout_rate=dropout).to(
                device
            )

        g_optimizer = torch.optim.RMSprop(G.parameters(), lr=cfg.get("g_lr", 1e-4))
        d_optimizer = torch.optim.RMSprop(D.parameters(), lr=cfg.get("d_lr", 1e-4))
        v_optimizer = torch.optim.RMSprop(V.parameters(), lr=cfg.get("g_lr", 1e-4))

        la = cfg.get("lambda_wgan", 0.5)
        la_gp = cfg.get("lambda_gp", 10.0)
        n_critic = cfg.get("n_critic", 5) if la > 0 else 1
        batch_size = cfg.get("batch_size", 32)
        num_epochs = cfg.get("epochs", 200)
        post_method = cfg.get("post_method", "softmax")
        metric = cfg.get("reward_metric", "validity,qed")

        num_steps = data.train_count // batch_size
        module_logger.info(
            "TRAINING_STARTED | epochs=%d | steps_per_epoch=%d | batch_size=%d | n_critic=%d | "
            "lambda_wgan=%s | lambda_gp=%s | post_method=%s | reward_metric=%s | vqc_trainable=%s | "
            "reward_backend=%s",
            num_epochs,
            num_steps,
            batch_size,
            n_critic,
            la,
            la_gp,
            post_method,
            metric,
            cfg.get("vqc_trainable", False),
            reward_backend,
        )

        start_time = time.time()
        for epoch_i in range(num_epochs):
            losses = defaultdict(list)

            for a_step in range(num_steps):
                mols, _, _, a, x, _, _, _, _ = data.next_train_batch(batch_size)
                z = np.random.normal(0, 1, size=(batch_size, z_dim))

                a = torch.from_numpy(a).to(device).long()
                x = torch.from_numpy(x).to(device).long()
                a_tensor = _label2onehot(a, b_dim, device)
                x_tensor = _label2onehot(x, m_dim, device)
                z = torch.from_numpy(z).to(device).float()

                cur_step = num_steps * epoch_i + a_step

                # 1. Train the discriminator.
                logits_real, _ = D(a_tensor, None, x_tensor)

                edges_logits, nodes_logits = G(z)
                (edges_hat, nodes_hat) = postprocess(
                    (edges_logits, nodes_logits), post_method
                )
                logits_fake, _ = D(edges_hat, None, nodes_hat)

                eps = torch.rand(logits_real.size(0), 1, 1, 1).to(device)
                x_int0 = (eps * a_tensor + (1.0 - eps) * edges_hat).requires_grad_(True)
                x_int1 = (
                    eps.squeeze(-1) * x_tensor + (1.0 - eps.squeeze(-1)) * nodes_hat
                ).requires_grad_(True)
                grad0, grad1 = D(x_int0, None, x_int1)
                grad_penalty = gradient_penalty_fn(
                    device, grad0, x_int0
                ) + gradient_penalty_fn(device, grad1, x_int1)

                d_loss_real = torch.mean(logits_real)
                d_loss_fake = torch.mean(logits_fake)
                loss_D = -d_loss_real + d_loss_fake + la_gp * grad_penalty

                if cur_step % n_critic != 0 and la > 0:
                    g_optimizer.zero_grad()
                    d_optimizer.zero_grad()
                    v_optimizer.zero_grad()
                    loss_D.backward()
                    d_optimizer.step()

                # 2. Generator and reward-network update.
                edges_logits, nodes_logits = G(z)
                (edges_hat, nodes_hat) = postprocess(
                    (edges_logits, nodes_logits), post_method
                )
                logits_fake, _ = D(edges_hat, None, nodes_hat)

                if framework == "molgan_qrl":
                    # The released code feeds only the node matrix, flattened
                    # and truncated to 9 values, into the hybrid reward module,
                    # and applies the sigmoid outside the model.
                    value_logit_real = torch.sigmoid(V(x_tensor))
                    value_logit_fake = torch.sigmoid(V(nodes_hat))
                else:
                    # The classical reward network is an RGCN Discriminator;
                    # the official classical solver passes torch.sigmoid as its
                    # activation, so no second sigmoid is applied here.
                    value_logit_real, _ = V(a_tensor, None, x_tensor, torch.sigmoid)
                    value_logit_fake, _ = V(edges_hat, None, nodes_hat, torch.sigmoid)

                reward_r = (
                    torch.from_numpy(chemistry_reward(mols, data, metric, data_root))
                    .to(device)
                    .float()
                )
                reward_f = _get_reward(
                    data, nodes_hat, edges_hat, post_method, metric, data_root, device
                )

                loss_G = -logits_fake
                # Original TF loss_V used squares; the official PyTorch port
                # uses absolute values, and the paper's eq. 5 states L1.
                loss_V = torch.abs(value_logit_real - reward_r) + torch.abs(
                    value_logit_fake - reward_f
                )
                loss_RL = -value_logit_fake

                loss_G = torch.mean(loss_G)
                loss_V = torch.mean(loss_V)
                loss_RL = torch.mean(loss_RL)

                alpha = torch.abs(loss_G.detach() / loss_RL.detach()).detach()
                train_step_G = (
                    cur_la_step(la, epoch_i, num_epochs, cfg) * loss_G
                    + (1 - cur_la_step(la, epoch_i, num_epochs, cfg)) * alpha * loss_RL
                )
                train_step_V = loss_V

                if cur_step % n_critic == 0:
                    g_optimizer.zero_grad()
                    d_optimizer.zero_grad()
                    v_optimizer.zero_grad()
                    train_step_G.backward(retain_graph=True)
                    train_step_V.backward(retain_graph=True)
                    g_optimizer.step()
                    v_optimizer.step()

                losses["l_G"].append(loss_G.item())
                losses["l_D"].append(loss_D.item())
                losses["l_RL"].append(loss_RL.item())
                losses["l_V"].append(loss_V.item())

            module_logger.info(
                "TRAIN_EPOCH_COMPLETED | epoch=%d/%d | loss_G=%.6f | loss_D=%.6f | loss_RL=%.6f | loss_V=%.6f",
                epoch_i + 1,
                num_epochs,
                float(np.mean(losses["l_G"])),
                float(np.mean(losses["l_D"])),
                float(np.mean(losses["l_RL"])),
                float(np.mean(losses["l_V"])),
            )

        training_seconds = time.time() - start_time
        module_logger.info(
            "TRAINING_COMPLETED | wall_clock_seconds=%.1f", training_seconds
        )

        # 3. Evaluation: generate the full validation-size sample set, as the
        # paper does (497 molecules for the 5k dataset, 13,317 for 130k).
        module_logger.info("EVALUATION_STARTED | split=generated-samples")
        n_eval = cfg.get("n_eval_samples") or data.validation_count
        G.eval()
        with torch.no_grad():
            z = torch.randn(n_eval, z_dim, device=device)
            edges_logits, nodes_logits = G(z)
        mols = _get_gen_mols(data, nodes_logits, edges_logits, post_method)

        m0, m1 = all_scores(mols, data, norm=True, data_root=data_root)
        nvu = nvu_count(mols)
        mean_or_none = lambda arr: float(np.mean(arr)) if len(arr) else None  # noqa: E731

        metrics = {
            "framework": framework,
            "reward_backend": reward_backend if framework == "molgan_qrl" else None,
            "vqc_trainable": bool(cfg.get("vqc_trainable", False))
            if framework == "molgan_qrl"
            else None,
            "seed": seed,
            "n_generated": n_eval,
            "n_valid_molecules": len(m0["QED"]) if len(m0["QED"]) else 0,
            "validity_percent": float(m1["valid"]),
            "uniqueness_percent": float(m1["unique"]),
            "novelty_percent": float(m1["novel"]),
            "diversity": mean_or_none(m0["diverse"]),
            "nvu": nvu,
            "qed": mean_or_none(m0["QED"]),
            "np_score": mean_or_none(m0["NP"]),
            "sa_score": mean_or_none(m0["SA"]),
            "dc_score": mean_or_none(m0["drugcand"]),
            "training_seconds": training_seconds,
        }
        module_logger.info(
            "EVALUATION_COMPLETED | split=generated-samples | validity=%.4f | uniqueness=%.4f | nvu=%d",
            metrics["validity_percent"],
            metrics["uniqueness_percent"],
            metrics["nvu"],
        )
        el.write_json(run_dir / "metrics.json", metrics)
        module_logger.info(
            "METRICS_WRITTEN | validity=%.4f | uniqueness=%.4f | novelty=%.4f | nvu=%d | qed=%.4f",
            metrics["validity_percent"],
            metrics["uniqueness_percent"],
            metrics["novelty_percent"],
            metrics["nvu"],
            metrics["qed"] or 0.0,
        )

        status.update(status="COMPLETED", completed_at=el.utc_now())
        status["config_sha256"] = el.sha256(run_dir / "config_snapshot.json")
        status["metrics_sha256"] = el.sha256(run_dir / "metrics.json")
        el.write_json(run_dir / "run_status.json", status)
        module_logger.info("RUN_COMPLETED | run_id=%s", run_id)
        return metrics

    except Exception as exc:
        status.update(
            status="FAILED",
            completed_at=el.utc_now(),
            error={"type": type(exc).__name__, "message": str(exc)},
        )
        el.write_json(run_dir / "run_status.json", status)
        module_logger.exception("RUN_FAILED | run_id=%s", run_id)
        raise


def cur_la_step(la, epoch_i, num_epochs, cfg):
    """Current RL mixing coefficient.

    The released base QRL and the classical baseline keep lambda constant
    from epoch 0 (their solvers set cur_la = self.la unconditionally); the
    optional warmup/ramp schedule reproduces the paper's stabilized variants
    (eq. 13) and is off by default.
    """
    if epoch_i < 0:  # pragma: no cover - kept from the official solver
        return 0.0
    warmup = int(cfg.get("warmup_epochs", 0))
    ramp = int(cfg.get("ramp_epochs", 0))
    if warmup <= 0 and ramp <= 0:
        return la
    if epoch_i < warmup:
        return 0.0
    if ramp > 0:
        return min(la, (epoch_i - warmup) / ramp * la)
    return la


run = train_and_evaluate
main = train_and_evaluate
