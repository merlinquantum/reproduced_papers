"""Classical models and training for the flexible-stride QCNN reproduction.

``ConvPoolNet`` with ``activation="none"`` and no biases is the *linear CPNN*:
the classical network whose forward pass the QCNNFS circuits evaluate
(conv -> average pool -> FC, no nonlinearity, Sec. III). Its trained kernel and
FC weights are loaded into the quantum model. The paper does not say how its
weights were obtained; training this model classically is the documented
reproduction assumption (LOG.md, Strategy).

The other models are baselines added by the reproduction (LOG.md, Fair
Baseline Plan): a ReLU CPNN with biases (B3), logistic regression on the 16
pixels (B2), and the two-convolution CCNN of Li et al. used in Fig. 6.

Activation note: the inputs are unit-norm 4x4 images (pixels about 0.25), so
PyTorch's default conv bias, uniform in +-0.5, dominates the pre-activation.
With ReLU, 4 of 5 seeds start with every unit inactive for every training
image and never train (LOG.md, 2026-12-10). The nonlinear baselines therefore
use LeakyReLU with negative slope ``LEAKY_SLOPE``; ``"relu"`` stays available.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.nn import functional as F

from .qcnnfs import output_side

logger = logging.getLogger(__name__)

ACTIVATIONS = ("none", "relu", "leaky_relu")
LEAKY_SLOPE = 0.01


def _activation(name: str) -> nn.Module:
    if name not in ACTIVATIONS:
        raise ValueError(f"Unknown activation {name!r}; expected one of {ACTIVATIONS}")
    if name == "none":
        return nn.Identity()
    if name == "relu":
        return nn.ReLU()
    return nn.LeakyReLU(LEAKY_SLOPE)


class ConvPoolNet(nn.Module):
    """Single-kernel conv -> activation -> average pool -> FC (the CPNN).

    Parameters
    ----------
    image_side : int
        M, the input side.
    kernel_size : int
        N, the convolution window.
    conv_stride : int
        s, the convolution stride.
    pool_size : int
        N', the average-pooling window.
    pool_stride : int
        s', the pooling stride.
    num_classes : int
        K, the number of outputs.
    activation : str
        ``"none"`` for the linear CPNN that QCNNFS implements, ``"relu"`` or
        ``"leaky_relu"``.
    bias : bool
        Whether conv and FC layers have biases. QCNNFS has none.
    """

    def __init__(
        self,
        image_side: int,
        kernel_size: int,
        conv_stride: int,
        pool_size: int,
        pool_stride: int,
        num_classes: int,
        activation: str,
        bias: bool,
    ):
        super().__init__()
        conv_side = output_side(image_side, kernel_size, conv_stride)
        pool_side = output_side(conv_side, pool_size, pool_stride)
        self.conv = nn.Conv2d(1, 1, kernel_size, stride=conv_stride, bias=bias)
        self.activation = _activation(activation)
        self.pool_size = pool_size
        self.pool_stride = pool_stride
        self.fc = nn.Linear(pool_side**2, num_classes, bias=bias)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.activation(self.conv(images))
        pooled = F.avg_pool2d(features, self.pool_size, stride=self.pool_stride)
        return self.fc(pooled.flatten(1))


class ConvConvNet(nn.Module):
    """Two-convolution network (CCNN): conv -> act -> conv -> act -> FC.

    Li et al. (QST 5, 044003) replace the pooling layer with a second
    convolution; the paper's Fig. 6 calls this architecture CCNN.

    Parameters
    ----------
    image_side : int
        M, the input side.
    kernel_size : int
        Window of both convolutions.
    conv_stride : int
        Stride of the first convolution.
    second_stride : int
        Stride of the second convolution.
    num_classes : int
        K, the number of outputs.
    activation : str
        ``"none"``, ``"relu"`` or ``"leaky_relu"``.
    bias : bool
        Whether layers have biases.
    """

    def __init__(
        self,
        image_side: int,
        kernel_size: int,
        conv_stride: int,
        second_stride: int,
        num_classes: int,
        activation: str,
        bias: bool,
    ):
        super().__init__()
        first_side = output_side(image_side, kernel_size, conv_stride)
        second_side = output_side(first_side, kernel_size, second_stride)
        self.conv1 = nn.Conv2d(1, 1, kernel_size, stride=conv_stride, bias=bias)
        self.conv2 = nn.Conv2d(1, 1, kernel_size, stride=second_stride, bias=bias)
        self.activation = _activation(activation)
        self.fc = nn.Linear(second_side**2, num_classes, bias=bias)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.activation(self.conv1(images))
        features = self.activation(self.conv2(features))
        return self.fc(features.flatten(1))


class ChannelConvPoolNet(nn.Module):
    """Multi-channel conv -> activation -> average pool -> FC (Phase 4 classical family).

    The classical size ladder of the Phase 4 noise study: one convolution
    with ``channels`` filters of ``kernel_size`` (stride 1, bias), the
    activation, a 2x2 average pool with stride 2 (floor), and a linear layer
    with bias. Parameters: ``c (k^2 + 1) + c q^2 K + K`` with ``q`` the pooled
    side and ``K`` the number of classes.

    Parameters
    ----------
    image_side : int
        Input side M.
    kernel_size : int
        Convolution window k.
    channels : int
        Number of convolution filters c (the width knob).
    num_classes : int
        K, the number of outputs.
    activation : str
        ``"none"``, ``"relu"`` or ``"leaky_relu"``.
    """

    POOL = 2

    def __init__(
        self,
        image_side: int,
        kernel_size: int,
        channels: int,
        num_classes: int,
        activation: str,
    ):
        super().__init__()
        conv_side = output_side(image_side, kernel_size, 1)
        pooled_side = output_side(conv_side, self.POOL, self.POOL)
        self.conv = nn.Conv2d(1, channels, kernel_size, stride=1, bias=True)
        self.activation = _activation(activation)
        self.fc = nn.Linear(channels * pooled_side**2, num_classes, bias=True)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.activation(self.conv(images))
        pooled = F.avg_pool2d(features, self.POOL, stride=self.POOL)
        return self.fc(pooled.flatten(1))


class GaussianPixelNoise(nn.Module):
    """Add fresh Gaussian pixel noise on every forward pass, then normalise.

    Wraps a classifier for the Phase 4 noise study. Every call draws a new
    ``N(0, sigma^2)`` value per pixel from the wrapper's own generator (in
    training and in evaluation), adds it to the [0, 1]-scale pixels, divides
    each image by its Frobenius norm, and calls the wrapped model. So an image
    seen twice is seen with two different noise draws. ``reseed`` fixes the
    stream, for example before the test evaluation, so test numbers are
    reproducible. The wrapper has no parameters.

    Parameters
    ----------
    model : torch.nn.Module
        Classifier taking ``(batch, 1, M, M)`` normalised images.
    sigma : float
        Noise standard deviation in [0, 1] pixel units.
    seed : int
        Initial seed of the noise generator.
    """

    def __init__(self, model: nn.Module, sigma: float, seed: int):
        super().__init__()
        if sigma < 0:
            raise ValueError(f"sigma must be non-negative, got {sigma}")
        self.model = model
        self.sigma = float(sigma)
        self.generator = torch.Generator()
        self.reseed(seed)

    def reseed(self, seed: int) -> None:
        """Restart the noise stream from ``seed``."""
        self.generator.manual_seed(int(seed))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if self.sigma > 0:
            noise = torch.randn(
                images.shape, generator=self.generator, dtype=images.dtype
            ).to(images.device)
            images = images + self.sigma * noise
        norms = images.flatten(1).norm(dim=1).clamp_min(1e-12)
        return self.model(images / norms.view(-1, 1, 1, 1))


class LogisticRegression(nn.Module):
    """Multinomial logistic regression on the flattened normalised pixels (B2)."""

    def __init__(self, image_side: int, num_classes: int):
        super().__init__()
        self.linear = nn.Linear(image_side**2, num_classes, bias=True)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.linear(images.flatten(1))


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@dataclass
class TrainingResult:
    """Outcome of training one model at one learning rate."""

    model: nn.Module
    learning_rate: float
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_accuracy: list[float] = field(default_factory=list)


@torch.no_grad()
def evaluate(
    model: nn.Module, images: torch.Tensor, targets: torch.Tensor
) -> tuple[float, float]:
    """Return ``(mean cross-entropy loss, accuracy)`` of a model on a split."""
    model.eval()
    logits = model(images)
    loss = F.cross_entropy(logits, targets).item()
    accuracy = (logits.argmax(dim=1) == targets).double().mean().item()
    return loss, accuracy


def train_model(
    model: nn.Module,
    train: tuple[torch.Tensor, torch.Tensor],
    val: tuple[torch.Tensor, torch.Tensor],
    learning_rate: float,
    epochs: int,
    batch_size: int,
    seed: int,
    tag: str,
    on_epoch: Callable[[], None] | None = None,
) -> TrainingResult:
    """Train with Adam and cross-entropy, logging every epoch.

    Gradients come from autograd (backpropagation). No quantum parameter is
    trained, because QCNNFS loads classically trained weights.

    Parameters
    ----------
    model : torch.nn.Module
        Model to train in place.
    train, val : tuple of torch.Tensor
        ``(images, targets)`` for training and validation.
    learning_rate : float
        Adam learning rate.
    epochs : int
        Full passes over the training set.
    batch_size : int
        Mini-batch size.
    seed : int
        Seed for batch shuffling.
    tag : str
        Identifier included in every log line (model, pair, stride, seed, lr).
    on_epoch : callable | None
        Called with no argument after every completed epoch, for example to
        update sweep progress. Default value is None.

    Returns
    -------
    TrainingResult
        The trained model (final epoch, the predeclared checkpoint rule) and
        per-epoch train loss, validation loss and validation accuracy.
    """
    train_images, train_targets = train
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    generator = torch.Generator().manual_seed(seed)
    result = TrainingResult(model=model, learning_rate=learning_rate)
    n_train = train_images.shape[0]
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(n_train, generator=generator)
        total = 0.0
        for start in range(0, n_train, batch_size):
            batch = order[start : start + batch_size]
            optimizer.zero_grad()
            loss = F.cross_entropy(model(train_images[batch]), train_targets[batch])
            loss.backward()
            optimizer.step()
            total += loss.item() * batch.numel()
        val_loss, val_accuracy = evaluate(model, *val)
        result.train_loss.append(total / n_train)
        result.val_loss.append(val_loss)
        result.val_accuracy.append(val_accuracy)
        logger.info(
            "TRAIN_EPOCH_COMPLETED | %s | epoch=%d/%d | train_loss=%.6f | "
            "val_loss=%.6f | val_accuracy=%.6f",
            tag,
            epoch,
            epochs,
            result.train_loss[-1],
            val_loss,
            val_accuracy,
        )
        if on_epoch is not None:
            on_epoch()
    return result


def train_with_lr_selection(
    build_model,
    train: tuple[torch.Tensor, torch.Tensor],
    val: tuple[torch.Tensor, torch.Tensor],
    learning_rates: list[float],
    epochs: int,
    batch_size: int,
    seed: int,
    tag: str,
    on_epoch: Callable[[], None] | None = None,
) -> tuple[TrainingResult, list[dict]]:
    """Train one model per learning rate and keep the best final validation accuracy.

    Selection rule (predeclared in LOG.md): maximise final-epoch validation
    accuracy; ties go to the smaller learning rate.

    Parameters
    ----------
    build_model : callable
        Zero-argument factory returning a freshly initialised model. It is
        called after re-seeding torch with ``seed``, so initialisation is
        reproducible per seed.
    train, val : tuple of torch.Tensor
        Training and validation splits.
    learning_rates : list of float
        Candidate Adam learning rates.
    epochs, batch_size, seed : int
        Training settings.
    tag : str
        Log identifier.
    on_epoch : callable | None
        Passed to ``train_model``; called after every epoch of every learning
        rate. Default value is None.

    Returns
    -------
    tuple
        The selected ``TrainingResult`` and one summary dict per candidate.
    """
    candidates = []
    best: TrainingResult | None = None
    for learning_rate in sorted(learning_rates):
        torch.manual_seed(seed)
        model = build_model()
        result = train_model(
            model,
            train,
            val,
            learning_rate,
            epochs,
            batch_size,
            seed,
            f"{tag} | lr={learning_rate:g}",
            on_epoch,
        )
        candidates.append(
            {
                "learning_rate": learning_rate,
                "final_val_accuracy": result.val_accuracy[-1],
                "final_val_loss": result.val_loss[-1],
                "final_train_loss": result.train_loss[-1],
            }
        )
        if best is None or result.val_accuracy[-1] > best.val_accuracy[-1]:
            best = result
    logger.info(
        "MODEL_SELECTED | %s | lr=%g | val_accuracy=%.6f",
        tag,
        best.learning_rate,
        best.val_accuracy[-1],
    )
    best.model = copy.deepcopy(best.model)
    return best, candidates
