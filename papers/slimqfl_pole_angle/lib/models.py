"""Device-batched models: QSNN / QNN (paper Figs. 2-3), MLP and logistic regression.

Every model keeps its parameters as named groups of tensors with a leading
``devices`` dimension, so all federated devices of a round train in one forward
and backward pass. A group is the unit of local training phases and of uplink
messages:

- QSNN: ``pole`` (4, one measurement angle per qubit, Eq. 11) and ``angle``
  (36 = 3 layers x 4 qubits x RX/RY/RZ).
- MLP 16-h-C: ``head`` (output layer, h*C + C) and ``body`` (hidden layer,
  16*h + h).
- Logistic regression: ``head`` (16*C + C).
"""

from __future__ import annotations

import math

import torch

from .simulator import (
    ENCODER_LAYOUTS,
    apply_pqc,
    cnot_ring_permutation,
    complex_dtype_for,
    encode_features,
    pauli_z_x_expectations,
    pole_observables,
)


class QSNN:
    """Quantum slimmable neural network with trainable measurement (Fig. 3).

    With the pole fixed at zero this is the QNN of Fig. 2 (Vanilla QFL).

    Parameters
    ----------
    num_qubits : int
        Number of qubits (4 in the paper).
    num_layers : int
        PQC layers; 3 layers give the 36 angle parameters implied by Table 2.
    num_classes : int
        Number of classes read from qubits 0..C-1.
    observable_scale : float
        ``w`` of Table 2: logits = w * <M_theta_k>.
    dtype : torch.dtype
        Real simulation dtype.
    """

    group_names = ("pole", "angle")

    def __init__(
        self,
        num_qubits,
        num_layers,
        num_classes,
        observable_scale,
        encoder_layout,
        dtype,
    ):
        if num_classes > num_qubits:
            raise ValueError("One qubit per class is required")
        self.num_qubits = num_qubits
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.observable_scale = observable_scale
        if encoder_layout not in ENCODER_LAYOUTS:
            raise ValueError(f"Unknown encoder layout {encoder_layout!r}")
        self.encoder_layout = encoder_layout
        self.dtype = dtype
        self.cdtype = complex_dtype_for(dtype)
        self.ring_perm = cnot_ring_permutation(num_qubits)

    def group_shapes(self) -> dict[str, tuple[int, ...]]:
        """Per-device shape of every parameter group."""
        return {
            "pole": (self.num_qubits,),
            "angle": (self.num_layers, self.num_qubits, 3),
        }

    def init_parameters(
        self, generator: torch.Generator, init_cfg: dict
    ) -> dict[str, torch.Tensor]:
        """Global initial parameters (one copy, no device dimension).

        Angles are U(-pi, pi) (torchquantum's default for trainable rotations);
        poles start at ``init_cfg['pole_init']`` (0 = Z readout).
        """
        shapes = self.group_shapes()
        angle = (
            torch.rand(shapes["angle"], generator=generator, dtype=torch.float64) * 2
            - 1
        ) * math.pi
        pole = torch.full(
            shapes["pole"], float(init_cfg["pole_init"]), dtype=torch.float64
        )
        return {"pole": pole.to(self.dtype), "angle": angle.to(self.dtype)}

    def logits(
        self, params: dict[str, torch.Tensor], features: torch.Tensor
    ) -> torch.Tensor:
        """Class logits ``(devices, batch, C)`` for features ``(devices, batch, 16)``."""
        ring_perm = self.ring_perm.to(features.device)
        state = encode_features(
            features, self.num_qubits, self.cdtype, self.encoder_layout
        )
        state = apply_pqc(state, params["angle"], ring_perm)
        z_values, x_values = pauli_z_x_expectations(state, self.num_qubits)
        observables = pole_observables(z_values, x_values, params["pole"])
        return self.observable_scale * observables[..., : self.num_classes]


class MLP:
    """Two-layer ReLU perceptron 16-h-C (Classical FL stand-in; architecture ours)."""

    group_names = ("head", "body")

    def __init__(self, num_features, hidden, num_classes, dtype):
        self.num_features = num_features
        self.hidden = hidden
        self.num_classes = num_classes
        self.dtype = dtype

    def group_shapes(self) -> dict[str, tuple[int, ...]]:
        """Per-device shape of every parameter group (flattened)."""
        return {
            "head": (self.hidden * self.num_classes + self.num_classes,),
            "body": (self.num_features * self.hidden + self.hidden,),
        }

    def init_parameters(
        self, generator: torch.Generator, init_cfg: dict
    ) -> dict[str, torch.Tensor]:
        """PyTorch ``nn.Linear`` default init: U(-1/sqrt(fan_in), 1/sqrt(fan_in))."""

        def uniform(count, fan_in):
            bound = 1.0 / math.sqrt(fan_in)
            return (
                torch.rand(count, generator=generator, dtype=torch.float64) * 2 - 1
            ) * bound

        shapes = self.group_shapes()
        return {
            "head": uniform(shapes["head"][0], self.hidden).to(self.dtype),
            "body": uniform(shapes["body"][0], self.num_features).to(self.dtype),
        }

    def logits(self, params, features):
        """Class logits ``(devices, batch, C)``."""
        devices = features.shape[0]
        body = params["body"]
        weight1 = body[:, : self.num_features * self.hidden].reshape(
            devices, self.num_features, self.hidden
        )
        bias1 = body[:, self.num_features * self.hidden :].unsqueeze(1)
        head = params["head"]
        weight2 = head[:, : self.hidden * self.num_classes].reshape(
            devices, self.hidden, self.num_classes
        )
        bias2 = head[:, self.hidden * self.num_classes :].unsqueeze(1)
        hidden = torch.relu(features @ weight1 + bias1)
        return hidden @ weight2 + bias2


class LogisticRegression:
    """Multinomial logistic regression 16 -> C (classical control, proxy D4)."""

    group_names = ("head",)

    def __init__(self, num_features, num_classes, dtype):
        self.num_features = num_features
        self.num_classes = num_classes
        self.dtype = dtype

    def group_shapes(self):
        """Per-device shape of the single parameter group."""
        return {"head": (self.num_features * self.num_classes + self.num_classes,)}

    def init_parameters(self, generator, init_cfg):
        """``nn.Linear`` default init."""
        bound = 1.0 / math.sqrt(self.num_features)
        count = self.group_shapes()["head"][0]
        values = (
            torch.rand(count, generator=generator, dtype=torch.float64) * 2 - 1
        ) * bound
        return {"head": values.to(self.dtype)}

    def logits(self, params, features):
        """Class logits ``(devices, batch, C)``."""
        devices = features.shape[0]
        head = params["head"]
        weight = head[:, : self.num_features * self.num_classes].reshape(
            devices, self.num_features, self.num_classes
        )
        bias = head[:, self.num_features * self.num_classes :].unsqueeze(1)
        return features @ weight + bias


def build_model(
    model_cfg: dict, num_features: int, num_classes: int, dtype: torch.dtype
):
    """Build the model named by ``model_cfg['kind']``.

    Raises
    ------
    ValueError
        If the kind is unknown.
    """
    kind = model_cfg["kind"]
    if kind == "qsnn":
        if num_features != 4 * model_cfg["num_qubits"]:
            raise ValueError("The QSNN encoder needs 4 features per qubit")
        return QSNN(
            model_cfg["num_qubits"],
            model_cfg["num_layers"],
            num_classes,
            model_cfg["observable_scale_w"],
            model_cfg["encoder_layout"],
            dtype,
        )
    if kind == "qsnn_photonic":
        # Imported here so the gate-model reproduction does not require MerLin.
        from .models_merlin import NUM_PIXELS, PhotonicQSNN

        if num_features != NUM_PIXELS:
            raise ValueError("The photonic QSNN encoder needs 16 features")
        return PhotonicQSNN(
            num_classes,
            model_cfg["observable_scale_w"],
            model_cfg["encoding_scale"],
            dtype,
        )
    if kind == "mlp":
        return MLP(num_features, model_cfg["hidden"], num_classes, dtype)
    if kind == "logistic":
        return LogisticRegression(num_features, num_classes, dtype)
    raise ValueError(f"Unknown model kind {kind!r}")


def group_sizes(model) -> dict[str, int]:
    """Number of scalar parameters in every group."""
    return {name: math.prod(shape) for name, shape in model.group_shapes().items()}
