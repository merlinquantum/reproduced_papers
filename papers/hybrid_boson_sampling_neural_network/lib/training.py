"""Training of the hybrid boson-sampling kernel model (Eq. 11) and its Nystrom variant.

Training follows the reference ``bsnn_simulation.ipynb`` (commit 4d425bf):
full batch, so every epoch is exactly one Adam step on the loss over the whole
``N_train x N_train`` Gram matrix. At each evaluated epoch the updated network
embeds train and test points, the kernels are recomputed and a
precomputed-kernel SVM gives the test accuracy (Fig. 4). The reference code
uses train embeddings from before the step and test embeddings from after it;
here both come from the updated network (a deviation listed in the README).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import torch

from .data import SplitData
from .kernels import KernelSpec, blockwise_kernel_mse, kernel_block, kernel_matrix
from .mesh import n_circuit_parameters
from .models import EmbeddingNetwork, count_parameters
from .svm import precomputed_accuracies

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingSettings:
    """Optimisation and evaluation settings shared by every kernel model.

    Attributes
    ----------
    hidden_dims : tuple of int
        Hidden widths of the embedding network (empty for the paper's model).
    epochs : int
        Number of epochs (= Adam steps, full batch).
    lr : float
        Adam learning rate.
    train_block_size, eval_block_size : int
        Block sizes of the gradient and evaluation kernels.
    eval_every : int
        Evaluate every this many epochs; the final epoch is always evaluated and
        0 evaluates only the final epoch.
    c_value : float
        SVM regularisation used for reported accuracies.
    """

    hidden_dims: tuple[int, ...]
    epochs: int
    lr: float
    train_block_size: int
    eval_block_size: int
    eval_every: int
    c_value: float


def seed_like_reference(seed: int) -> None:
    """Reproduce the reference RNG consumption before the network is built.

    The reference calls ``set_all_seeds(seed)`` and prints ``torch.rand(3)`` and
    ``np.random.rand(3)`` before constructing the model, so the default
    ``nn.Linear`` initialisation draws from that point of the CPU stream.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.rand(3)
    np.random.rand(3)


def build_embedding_network(
    input_dim: int,
    output_dim: int,
    hidden_dims: Sequence[int],
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> EmbeddingNetwork:
    """Create the network on the CPU in float32 (reference initialisation), then move it."""
    seed_like_reference(seed)
    network = EmbeddingNetwork(input_dim, output_dim, tuple(hidden_dims))
    return network.to(device=device, dtype=dtype)


def median_gamma(embedding: torch.Tensor, max_points: int = 2000) -> float:
    """``1 / median ||x~_i - x~_j||^2`` over distinct pairs (Gaussian-kernel control)."""
    points = embedding[:max_points]
    distances = torch.cdist(points, points) ** 2
    upper = distances[
        torch.triu(torch.ones_like(distances, dtype=torch.bool), diagonal=1)
    ]
    median = float(upper.median())
    if median <= 0:
        raise ValueError("Median squared distance is zero; cannot set gamma")
    return 1.0 / median


def embed(
    network: EmbeddingNetwork, features: torch.Tensor, device, dtype
) -> torch.Tensor:
    """Network output without gradients."""
    network.eval()
    with torch.no_grad():
        output = network(features.to(device=device, dtype=dtype))
    network.train()
    return output


def compute_kernels(
    network: EmbeddingNetwork,
    data: SplitData,
    spec: KernelSpec,
    *,
    block_size: int,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None,
    include_test_gram: bool = False,
) -> dict:
    """Embeddings and exact-model kernels of the current network (no gradients)."""
    embedding_train = embed(network, data.x_train, device, dtype)
    embedding_test = embed(network, data.x_test, device, dtype)
    result = {
        "embedding_train": embedding_train,
        "embedding_test": embedding_test,
        "gram_train": kernel_matrix(
            embedding_train, None, spec, block_size=block_size, generator=generator
        ).numpy(),
        "gram_test": kernel_matrix(
            embedding_test,
            embedding_train,
            spec,
            block_size=block_size,
            generator=generator,
        ).numpy(),
    }
    if include_test_gram:
        result["gram_test_test"] = kernel_matrix(
            embedding_test, None, spec, block_size=block_size, generator=generator
        ).numpy()
    return result


def _training_loop(
    data: SplitData,
    spec: KernelSpec,
    network: EmbeddingNetwork,
    settings: TrainingSettings,
    *,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None,
    label: str,
) -> dict:
    x_train = data.x_train.to(device=device, dtype=dtype)
    y_train_device = data.y_train.to(device)
    y_train, y_test = data.y_train.numpy(), data.y_test.numpy()
    optimizer = torch.optim.Adam(network.parameters(), lr=settings.lr)
    logger.info(
        "TRAINING_STARTED | %s | kernel=%s | epochs=%d | optimizer=adam | lr=%g | "
        "full_batch=%d | trainable_params=%d",
        label,
        spec.kind,
        settings.epochs,
        settings.lr,
        len(y_train),
        count_parameters(network),
    )
    history = []
    kernels = None
    for epoch in range(1, settings.epochs + 1):
        started = time.perf_counter()
        optimizer.zero_grad()
        loss = blockwise_kernel_mse(
            network(x_train),
            y_train_device,
            spec,
            block_size=settings.train_block_size,
            generator=generator,
        )
        optimizer.step()
        record = {
            "epoch": epoch,
            "loss": loss,
            "train_seconds": time.perf_counter() - started,
        }
        logger.info(
            "TRAIN_EPOCH_COMPLETED | %s | epoch=%d/%d | loss=%.6f | lr=%g | seconds=%.2f",
            label,
            epoch,
            settings.epochs,
            loss,
            settings.lr,
            record["train_seconds"],
        )
        final_epoch = epoch == settings.epochs
        if final_epoch or (
            settings.eval_every > 0 and epoch % settings.eval_every == 0
        ):
            started = time.perf_counter()
            kernels = compute_kernels(
                network,
                data,
                spec,
                block_size=settings.eval_block_size,
                device=device,
                dtype=dtype,
                generator=generator,
                include_test_gram=final_epoch,
            )
            record["test_accuracy"] = precomputed_accuracies(
                kernels["gram_train"],
                y_train,
                kernels["gram_test"],
                y_test,
                settings.c_value,
            )["test_accuracy"]
            record["eval_seconds"] = time.perf_counter() - started
            logger.info(
                "EVALUATION_COMPLETED | %s | epoch=%d | split=test | accuracy=%.6f | seconds=%.2f",
                label,
                epoch,
                record["test_accuracy"],
                record["eval_seconds"],
            )
        history.append(record)
    return {"spec": spec, "network": network, "history": history, "kernels": kernels}


def train_kernel_model(
    data: SplitData,
    spec: KernelSpec,
    settings: TrainingSettings,
    *,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None,
    label: str,
) -> dict:
    """Train the embedding network with the kernel-target MSE (Eq. 11).

    For ``spec.kind == 'gaussian_embedding'`` (baseline B3) the network keeps the
    output size of the optical model with the same ``n_modes`` and ``depth``,
    and ``gamma`` is set by the median heuristic on the initial training
    embedding before training starts.

    Returns
    -------
    dict
        ``spec`` (final), ``network``, per-epoch ``history`` and the final
        ``kernels`` (embeddings and Gram matrices).
    """
    output_dim = n_circuit_parameters(spec.n_modes, spec.depth)
    network = build_embedding_network(
        data.n_features, output_dim, settings.hidden_dims, seed, device, dtype
    )
    if spec.kind == "gaussian_embedding":
        initial = embed(network, data.x_train, device, dtype)
        spec = replace(spec, gamma=median_gamma(initial))
        logger.info(
            "GAUSSIAN_CONTROL | %s | gamma=%.6g (median heuristic)", label, spec.gamma
        )
    return _training_loop(
        data,
        spec,
        network,
        settings,
        device=device,
        dtype=dtype,
        generator=generator,
        label=label,
    )


def _psd_pseudo_inverse(matrix: torch.Tensor, eps_rel: float) -> torch.Tensor:
    # Reference ``psd_pinv_eigh``: clamp eigenvalues at eps_rel * lambda_max.
    symmetric = 0.5 * (matrix + matrix.T)
    eigenvalues, eigenvectors = torch.linalg.eigh(symmetric)
    floor = eps_rel * torch.clamp(eigenvalues.max(), min=1e-12)
    inverse = (
        eigenvectors * (1.0 / torch.clamp(eigenvalues, min=floor))
    ) @ eigenvectors.T
    return 0.5 * (inverse + inverse.T)


def _nystrom_blocks(
    embedding: torch.Tensor, landmarks: torch.Tensor, spec: KernelSpec
) -> tuple[torch.Tensor, torch.Tensor]:
    landmark_embedding = embedding[landmarks]
    w_block = kernel_block(landmark_embedding, landmark_embedding, spec).to(
        torch.float64
    )
    c_block = kernel_block(embedding, landmark_embedding, spec).to(torch.float64)
    return w_block, c_block


def train_nystrom_model(
    data: SplitData,
    spec: KernelSpec,
    settings: TrainingSettings,
    *,
    n_landmarks: int,
    landmark_seed: int,
    eps_rel: float,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
    label: str,
) -> dict:
    """Fig. 5: train and evaluate with the Nystrom approximation (Eq. 16).

    Follows the reference ``Nystrom.ipynb``: random landmarks without
    replacement (``RandomState(landmark_seed)``), ``K~ = C W^+ C^T`` with an
    eigenvalue-clamped pseudo-inverse, unit diagonal, MSE loss on ``K~``; at
    evaluation ``K~_train`` and ``K~_test = C_te W^+ C_tr^T`` clipped to [0, 1].
    """
    if not spec.has_unit_diagonal or spec.shots is not None:
        raise ValueError("Nystrom runs use the ideal kernel only")
    n_train = len(data.y_train)
    n_landmarks = int(min(n_landmarks, n_train))
    if n_landmarks == n_train:
        landmark_indices = np.arange(n_train)
    else:
        landmark_indices = np.random.RandomState(landmark_seed).choice(
            n_train, size=n_landmarks, replace=False
        )
    landmarks = torch.as_tensor(landmark_indices, device=device)
    output_dim = n_circuit_parameters(spec.n_modes, spec.depth)
    network = build_embedding_network(
        data.n_features, output_dim, settings.hidden_dims, seed, device, dtype
    )
    x_train = data.x_train.to(device=device, dtype=dtype)
    labels = data.y_train.to(device)
    targets = (labels[:, None] == labels[None, :]).to(torch.float64)
    eye = torch.eye(n_train, dtype=torch.float64, device=device)
    optimizer = torch.optim.Adam(network.parameters(), lr=settings.lr)
    logger.info(
        "TRAINING_STARTED | %s | nystrom landmarks=%d | epochs=%d | optimizer=adam | lr=%g",
        label,
        n_landmarks,
        settings.epochs,
        settings.lr,
    )
    history = []
    for epoch in range(1, settings.epochs + 1):
        optimizer.zero_grad()
        w_block, c_block = _nystrom_blocks(network(x_train), landmarks, spec)
        approx = c_block @ _psd_pseudo_inverse(w_block, eps_rel) @ c_block.T
        approx = 0.5 * (approx + approx.T)
        approx = approx * (1 - eye) + eye
        loss = torch.mean((approx - targets) ** 2)
        loss.backward()
        optimizer.step()
        history.append({"epoch": epoch, "loss": float(loss.detach())})
        logger.info(
            "TRAIN_EPOCH_COMPLETED | %s | epoch=%d/%d | nystrom_loss=%.6f | lr=%g",
            label,
            epoch,
            settings.epochs,
            history[-1]["loss"],
            settings.lr,
        )
    with torch.no_grad():
        embedding_train = embed(network, data.x_train, device, dtype)
        embedding_test = embed(network, data.x_test, device, dtype)
        w_block, c_train = _nystrom_blocks(embedding_train, landmarks, spec)
        pseudo_inverse = _psd_pseudo_inverse(w_block, eps_rel)
        c_test = kernel_block(embedding_test, embedding_train[landmarks], spec).to(
            torch.float64
        )
        gram_train = c_train @ pseudo_inverse @ c_train.T
        gram_train = (0.5 * (gram_train + gram_train.T)).clamp(0.0, 1.0)
        gram_train.fill_diagonal_(1.0)
        gram_test = (c_test @ pseudo_inverse @ c_train.T).clamp(0.0, 1.0)
    accuracy = precomputed_accuracies(
        gram_train.cpu().numpy(),
        data.y_train.numpy(),
        gram_test.cpu().numpy(),
        data.y_test.numpy(),
        settings.c_value,
    )
    logger.info(
        "EVALUATION_COMPLETED | %s | split=test | nystrom landmarks=%d | accuracy=%.6f",
        label,
        n_landmarks,
        accuracy["test_accuracy"],
    )
    return {
        "history": history,
        "n_landmarks": n_landmarks,
        "landmark_fraction": n_landmarks / n_train,
        **accuracy,
    }


__all__ = [
    "TrainingSettings",
    "build_embedding_network",
    "compute_kernels",
    "embed",
    "median_gamma",
    "seed_like_reference",
    "train_kernel_model",
    "train_nystrom_model",
]
