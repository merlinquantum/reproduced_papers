"""Quantum metric learning on vowel formants with n-photon states (paper Fig. 4).

Ports ``metric_learning/{model,loss,train_simulation,train_hardware_n=*}.py`` of
light156/MultiphoQML @ 555e9e5.

Embedding: for an input ``x`` the circuit produces amplitudes over the output Fock
patterns; the embedding is the L2-normalized vector of their moduli, ``sqrt(p)``, so
the cosine similarity of two embeddings is the Bhattacharyya coefficient
``S_C(p, q) = sum_i sqrt(p_i q_i)`` (paper Fig. 4a).

Loss (code; the text only says "angular distance"): over all unordered pairs, mean of
``relu(t - S_C)`` for same-class pairs and ``relu(S_C - t)`` for different-class pairs,
threshold ``t`` (0.9 in Fig. 4) and zero margin.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .optimizers import SPSA
from .photonics import (
    COMPLEX_DTYPE,
    REAL_DTYPE,
    clements_mode_pairs,
    fock_amplitudes,
    fock_basis,
    mzi_mesh_unitary,
    one_indexed_pairs,
)

logger = logging.getLogger(__name__)

N_FEATURES = 12
N_MODES = 6

# Data/trainable block shared by both ansaetze (1-indexed in the authors' code).
_DATA_BLOCK_PAIRS = one_indexed_pairs([[1, 2], [3, 4], [5, 6], [2, 3], [4, 5]] * 2)
# Hardware ansatz: the chip's 15-MZI mesh without its (3,4) MZI of the first column,
# which acts on vacuum for inputs in modes 1 and 6 and is left at zero phase.
_HARDWARE_PAIRS = one_indexed_pairs(
    [[1, 2], [5, 6], [2, 3], [4, 5]] + [[1, 2], [3, 4], [5, 6], [2, 3], [4, 5]] * 2
)


def pairwise_loss(
    embeddings: torch.Tensor, labels: torch.Tensor, threshold: float
) -> torch.Tensor:
    """Authors' ``PairwiseLoss(threshold, margin=0, mode='all', if_mean=True)``.

    Embeddings are used as given (the models already return unit vectors). Same-class
    pairs use the strict upper triangle; different-class pairs the upper triangle
    (whose diagonal is empty).
    """
    similarity = embeddings @ embeddings.T
    same = labels[None, :] == labels[:, None]
    positive = similarity[torch.triu(same, diagonal=1)]
    negative = similarity[torch.triu(~same)]
    total = F.relu(threshold - positive).sum() + F.relu(negative - threshold).sum()
    return total / (positive.numel() + negative.numel())


def pair_accuracy(
    embeddings: torch.Tensor, labels: torch.Tensor, threshold: float
) -> float:
    """Authors' ``calc_pair_acc``: fraction of pairs on the correct side of ``t``.

    With every similarity above ``t`` only same-class pairs are right: for the 77
    test points this floor is 385 / 2926 = 13.16 %, the paper's epoch-0 value.
    """
    normalized = F.normalize(embeddings, p=2, dim=1)
    similarity = normalized @ normalized.T
    same = labels[None, :] == labels[:, None]
    same_pairs = torch.triu(same, diagonal=1)
    different_pairs = torch.triu(~same)
    correct = (similarity[same_pairs] > threshold).sum() + (
        similarity[different_pairs] < threshold
    ).sum()
    return float(correct) / float(same_pairs.sum() + different_pairs.sum())


def nearest_neighbour_accuracy(
    train_embeddings: torch.Tensor,
    train_labels: torch.Tensor,
    test_embeddings: torch.Tensor,
    test_labels: torch.Tensor,
) -> float:
    """1-NN class accuracy by cosine similarity (secondary metric, not in the paper)."""
    similarity = (
        F.normalize(test_embeddings, dim=1) @ F.normalize(train_embeddings, dim=1).T
    )
    predicted = train_labels[similarity.argmax(dim=1)]
    return float((predicted == test_labels).double().mean())


class QuantumMetricModel(nn.Module):
    """Photonic embedding of the authors' ``BQNN_simulation`` or ``BQNN_hardware``.

    Parameters
    ----------
    ansatz : str
        ``"simulation"`` (trainable 6-mode Clements mesh with output phases, then the
        10-MZI data block) or ``"hardware"`` (14 chip MZIs, 8 trainable internal phases,
        4 trainable external phases).
    input_occupation : tuple of int or None
        Fock input occupation vector (e.g. ``(1, 1, 0, 0, 0, 0)``).
    single_photon_amplitudes : list of complex or None
        Amplitudes of a single photon spread over the 6 modes; the authors' hardware
        n = 1 run used ``(|1> + i|6>)/sqrt(2)``. Exactly one of the two inputs is set.
    bunching : bool
        Keep bunched output patterns. The authors post-select collision-free outputs
        (False).
    freeze_circuit : bool
        If True only the input affine map ``x * k + b`` is trained (random-circuit
        control). Default value is False.

    Notes
    -----
    Parameters are created in the authors' order with ``torch.randn`` in float32
    (simulation) or as zeros/ones (hardware) before casting to float64, so a run seeded
    like theirs starts from the same point.
    """

    def __init__(
        self,
        ansatz: str,
        input_occupation: tuple[int, ...] | None,
        single_photon_amplitudes: list[complex] | None,
        bunching: bool,
        freeze_circuit: bool = False,
    ) -> None:
        super().__init__()
        if (input_occupation is None) == (single_photon_amplitudes is None):
            raise ValueError(
                "set exactly one of input_occupation and single_photon_amplitudes"
            )
        self.ansatz = ansatz
        self.input_occupation = input_occupation
        if single_photon_amplitudes is not None:
            amplitudes = torch.as_tensor(single_photon_amplitudes, dtype=COMPLEX_DTYPE)
            if amplitudes.shape != (N_MODES,) or not torch.isclose(
                amplitudes.abs().pow(2).sum(), torch.tensor(1.0, dtype=REAL_DTYPE)
            ):
                raise ValueError(
                    "single_photon_amplitudes must be a normalized length-6 vector"
                )
            self.register_buffer("single_photon_amplitudes", amplitudes)
            self.output_basis = fock_basis(N_MODES, 1, bunching=False)
        else:
            self.single_photon_amplitudes = None
            self.output_basis = fock_basis(
                N_MODES, sum(input_occupation), bunching=bunching
            )

        if ansatz == "simulation":
            self.mesh_pairs = clements_mode_pairs(N_MODES)
            self.params = nn.Parameter(torch.randn(len(self.mesh_pairs) * 2))
            self.output_phase = nn.Parameter(torch.randn(N_MODES))
            self.param_phi = nn.Parameter(torch.randn(4))
            self.param_theta = nn.Parameter(torch.randn(4))
            self.input_k = nn.Parameter(torch.randn(N_FEATURES))
            self.input_b = nn.Parameter(torch.randn(N_FEATURES))
            circuit_parameters = [
                self.params,
                self.output_phase,
                self.param_phi,
                self.param_theta,
            ]
        elif ansatz == "hardware":
            self.param_phi = nn.Parameter(torch.zeros(4))
            self.param_theta = nn.Parameter(torch.zeros(8))
            self.input_k = nn.Parameter(torch.ones(N_FEATURES))
            self.input_b = nn.Parameter(torch.zeros(N_FEATURES))
            circuit_parameters = [self.param_phi, self.param_theta]
        else:
            raise ValueError(f"unknown ansatz {ansatz!r}")
        self.double()
        if freeze_circuit:
            for parameter in circuit_parameters:
                parameter.requires_grad_(False)

    @property
    def embedding_dimension(self) -> int:
        """Number of output patterns, i.e. the embedding dimension."""
        return len(self.output_basis)

    def phases(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-sample ``(theta, phi)`` of the data block, shape ``(B, n_mzi)`` each.

        Feature ``x * k + b`` indices 0-2 and 6-8 are external phases, 3-5 and 9-11
        internal phases, interleaved with trainable MZIs as in ``get_batch_ansatz``.
        """
        scaled = x * self.input_k + self.input_b
        batch = x.shape[0]

        def tile(values: torch.Tensor) -> torch.Tensor:
            return values.expand(batch, -1)

        if self.ansatz == "simulation":
            phi = torch.cat(
                [
                    scaled[:, 0:3],
                    tile(self.param_phi[0:2]),
                    scaled[:, 6:9],
                    tile(self.param_phi[2:4]),
                ],
                dim=1,
            )
            theta = torch.cat(
                [
                    scaled[:, 3:6],
                    tile(self.param_theta[0:2]),
                    scaled[:, 9:12],
                    tile(self.param_theta[2:4]),
                ],
                dim=1,
            )
        else:
            zeros = torch.zeros(batch, 4, dtype=x.dtype, device=x.device)
            phi = torch.cat(
                [
                    zeros,
                    scaled[:, 0:3],
                    tile(self.param_phi[0:2]),
                    scaled[:, 6:9],
                    tile(self.param_phi[2:4]),
                ],
                dim=1,
            )
            theta = torch.cat(
                [
                    tile(self.param_theta[0:4]),
                    scaled[:, 3:6],
                    tile(self.param_theta[4:6]),
                    scaled[:, 9:12],
                    tile(self.param_theta[6:8]),
                ],
                dim=1,
            )
        return theta, phi

    def unitaries(self, x: torch.Tensor) -> torch.Tensor:
        """Per-sample circuit unitaries, shape ``(B, 6, 6)``."""
        theta, phi = self.phases(x)
        if self.ansatz == "simulation":
            start = mzi_mesh_unitary(
                N_MODES, self.mesh_pairs, self.params[15:30], self.params[0:15]
            )
            start = torch.diag(torch.exp(1j * self.output_phase.to(REAL_DTYPE))) @ start
            return mzi_mesh_unitary(N_MODES, _DATA_BLOCK_PAIRS, theta, phi) @ start
        return mzi_mesh_unitary(N_MODES, _HARDWARE_PAIRS, theta, phi)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Unit-norm ``sqrt(p)`` embeddings, shape ``(B, embedding_dimension)``."""
        unitaries = self.unitaries(x)
        if self.single_photon_amplitudes is not None:
            amplitudes = unitaries @ self.single_photon_amplitudes.to(unitaries.device)
        else:
            amplitudes = fock_amplitudes(
                unitaries, self.input_occupation, self.output_basis
            )
        return F.normalize(amplitudes.abs(), p=2, dim=1)


class ClassicalMetricModel(nn.Module):
    """Classical metric learner with the same embedding geometry.

    ``x -> tanh(W1 x + b1) -> W2 h + b2 -> sqrt(softmax(.))``: a non-negative
    unit-norm embedding of dimension ``d``, i.e. the square root of a probability
    vector like the photonic model's.
    """

    def __init__(self, embedding_dimension: int, hidden_width: int) -> None:
        super().__init__()
        self.hidden = nn.Linear(N_FEATURES, hidden_width)
        self.output = nn.Linear(hidden_width, embedding_dimension)
        self.double()

    @property
    def embedding_dimension(self) -> int:
        """Embedding dimension ``d``."""
        return self.output.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Unit-norm non-negative embeddings, shape ``(B, d)``."""
        return torch.sqrt(torch.softmax(self.output(torch.tanh(self.hidden(x))), dim=1))


class RawFeatureEmbedding(nn.Module):
    """No-training floor: the L2-normalized scaled features (d = 12) as the embedding.

    Min-max scaled formants are non-negative, so the cosine similarity lies in [0, 1]
    like the Bhattacharyya coefficient of the trained models (Phase 05 control).
    """

    embedding_dimension = N_FEATURES

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Unit-norm raw-feature embeddings, shape ``(B, 12)``."""
        return F.normalize(x, p=2, dim=1)


def build_model(cfg_model: dict) -> nn.Module:
    """Construct the configured metric-learning model."""
    kind = cfg_model["kind"]
    if kind == "quantum":
        input_state = cfg_model["input_state"]
        occupation, amplitudes = None, None
        if isinstance(input_state, dict):
            # {"real": [...], "imag": [...]} encodes a single photon spread over modes.
            amplitudes = [
                complex(r, i) for r, i in zip(input_state["real"], input_state["imag"])
            ]
        else:
            occupation = tuple(int(v) for v in input_state)
        return QuantumMetricModel(
            ansatz=cfg_model["ansatz"],
            input_occupation=occupation,
            single_photon_amplitudes=amplitudes,
            bunching=cfg_model["bunching"],
            freeze_circuit=cfg_model["freeze_circuit"],
        )
    if kind == "merlin":
        # Phase 04 adaptation; imported lazily so the original path does not need MerLin.
        from .metric_learning_merlin import MerlinMetricModel

        return MerlinMetricModel(
            input_occupation=tuple(int(v) for v in cfg_model["input_state"]),
            indistinguishability=cfg_model["indistinguishability"],
        )
    if kind == "classical":
        return ClassicalMetricModel(
            cfg_model["embedding_dimension"], cfg_model["hidden_width"]
        )
    if kind == "raw_features":
        return RawFeatureEmbedding()
    raise ValueError(f"unknown model kind {kind!r}")


def count_trainable_parameters(model: nn.Module) -> int:
    """Number of trainable scalar parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def evaluate(model: nn.Module, splits: dict, threshold: float) -> dict[str, float]:
    """Loss and pairwise accuracy on the full train and test sets, plus 1-NN accuracy."""
    model.eval()
    with torch.no_grad():
        train_x, train_y = splits["train_full"]
        test_x, test_y = splits["test"]
        train_embeddings = model(train_x)
        test_embeddings = model(test_x)
        metrics = {
            "train_loss": float(pairwise_loss(train_embeddings, train_y, threshold)),
            "train_pair_accuracy": pair_accuracy(train_embeddings, train_y, threshold),
            "test_loss": float(pairwise_loss(test_embeddings, test_y, threshold)),
            "test_pair_accuracy": pair_accuracy(test_embeddings, test_y, threshold),
            "test_nn_accuracy": nearest_neighbour_accuracy(
                train_embeddings, train_y, test_embeddings, test_y
            ),
        }
    model.train()
    return metrics


def train(
    model: nn.Module, train_batches, splits: dict, cfg_training: dict, threshold: float
) -> dict:
    """Train with Adam (authors' simulation) or SPSA (authors' hardware protocol).

    Adam: ``lr`` with ReduceLROnPlateau on the minibatch loss (code: factor 0.1,
    patience 20), stopping when the learning rate drops below ``min_lr`` (5e-4) or
    after ``epochs`` steps. One "epoch" is one minibatch of 5 samples per class.
    SPSA: ``epochs`` steps with ``spsa_a``, ``spsa_c``.

    Returns
    -------
    dict
        ``history`` (per-epoch arrays, epoch 0 = before training) and ``final``
        metrics.
    """
    optimizer_name = cfg_training["optimizer"]
    epochs = cfg_training["epochs"]
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable and epochs != 0:
        raise ValueError(
            "a model without trainable parameters needs training.epochs = 0"
        )
    history: dict[str, list[float]] = {
        "epoch": [],
        "minibatch_loss": [],
        "learning_rate": [],
        "train_loss": [],
        "train_pair_accuracy": [],
        "test_loss": [],
        "test_pair_accuracy": [],
        "test_nn_accuracy": [],
    }

    def record(
        epoch: int, minibatch_loss: float, learning_rate: float
    ) -> dict[str, float]:
        metrics = evaluate(model, splits, threshold)
        history["epoch"].append(epoch)
        history["minibatch_loss"].append(minibatch_loss)
        history["learning_rate"].append(learning_rate)
        for key, value in metrics.items():
            history[key].append(value)
        logger.info(
            "EVALUATION_COMPLETED | split=train+test | epoch=%d | train_loss=%.6f | test_loss=%.6f | test_pair_accuracy=%.4f",
            epoch,
            metrics["train_loss"],
            metrics["test_loss"],
            metrics["test_pair_accuracy"],
        )
        return metrics

    if epochs == 0:
        # Evaluation-only model (raw-feature floor): one evaluation at epoch 0.
        logger.info(
            "TRAINING_STARTED | optimizer=none | max_epochs=0 | trainable_params=0"
        )
        record(0, float("nan"), 0.0)
        final = {key: values[-1] for key, values in history.items() if key != "epoch"}
        final["epochs_completed"] = 0
        final["stop_reason"] = "no_training"
        return {
            "history": {k: np.asarray(v) for k, v in history.items()},
            "final": final,
        }
    if optimizer_name == "adam":
        optimizer = torch.optim.Adam(trainable, lr=cfg_training["lr"])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            factor=cfg_training["plateau_factor"],
            patience=cfg_training["plateau_patience"],
        )
    elif optimizer_name == "spsa":
        spsa = SPSA(
            trainable,
            a=cfg_training["spsa_a"],
            c=cfg_training["spsa_c"],
            generator=torch.Generator().manual_seed(cfg_training["spsa_seed"]),
            alpha=cfg_training["spsa_alpha"],
            gamma=cfg_training["spsa_gamma"],
        )
    else:
        raise ValueError(f"unknown optimizer {optimizer_name!r}")

    logger.info(
        "TRAINING_STARTED | optimizer=%s | max_epochs=%d | trainable_params=%d | threshold=%.3f",
        optimizer_name,
        epochs,
        len(torch.nn.utils.parameters_to_vector(trainable)),
        threshold,
    )
    initial_lr = cfg_training["lr"] if optimizer_name == "adam" else spsa.gains()[0]
    record(0, float("nan"), initial_lr)
    stop_reason = "max_epochs"
    for epoch in range(1, epochs + 1):
        if (
            optimizer_name == "adam"
            and optimizer.param_groups[0]["lr"] < cfg_training["min_lr"]
        ):
            stop_reason = "min_lr"
            break
        x, y = next(train_batches)
        if optimizer_name == "adam":
            learning_rate = optimizer.param_groups[0]["lr"]
            loss = pairwise_loss(model(x), y, threshold)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            minibatch_loss = loss.item()
        else:
            learning_rate = spsa.gains()[0]
            loss_plus, loss_minus = spsa.step(
                lambda x=x, y=y: pairwise_loss(model(x), y, threshold)
            )
            minibatch_loss = 0.5 * (loss_plus + loss_minus)
        logger.info(
            "TRAIN_EPOCH_COMPLETED | epoch=%d/%d | minibatch_loss=%.6f | lr=%.4g",
            epoch,
            epochs,
            minibatch_loss,
            learning_rate,
        )
        record(epoch, minibatch_loss, learning_rate)
        if optimizer_name == "adam":
            scheduler.step(minibatch_loss)
    final = {key: values[-1] for key, values in history.items() if key != "epoch"}
    final["epochs_completed"] = history["epoch"][-1]
    final["stop_reason"] = stop_reason
    if not all(
        math.isfinite(v)
        for k, v in final.items()
        if isinstance(v, float) and k != "minibatch_loss"
    ):
        raise FloatingPointError(f"non-finite final metrics: {final}")
    return {"history": {k: np.asarray(v) for k, v in history.items()}, "final": final}
