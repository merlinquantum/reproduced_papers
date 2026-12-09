"""Models with named parameter groups: the sQNN and the classical controls.

Every model stores its parameters as a dict of flat tensors, one per group,
in transmission order: message ``i`` of the superposition-coded uplink carries
group ``i`` (paper Sec. III-C). The federated code averages each group
separately (Eq. 21), so models only expose:

- ``groups``: ordered group names;
- ``init_parameters(generator)``: initial dict of flat tensors;
- ``logits(parameters, features)``: full-model logits for evaluation;
- ``training_loss(parameters, features, labels)``: local training loss;
- ``group_sizes()``: parameter count per group.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as functional

from .simulator import (
    apply_pqc,
    complex_dtype_for,
    encode_features,
    pauli_expectations,
    pole_axis,
)


class SlimmableQNN:
    """sQNN of Fig. 2: state encoder, PQC (angle) and trainable measurement (pole).

    Groups, in transmission order: ``pole`` (2 parameters, message 1) and
    ``angle`` (``L * Q * 2`` parameters, message 2). Class ``l`` reads qubit
    ``l``: ``Pr(y = l) = softmax(beta <O_l>)`` (Eq. 12) with
    ``<O_l> = <n(pole) . sigma>`` on qubit ``l``, ``n`` one Bloch axis shared by
    all qubits (QM2ARL [22]: the pole has a polar and an azimuthal angle).

    Parameters
    ----------
    num_qubits : int
        Number of qubits ``Q`` (4 in Fig. 1).
    num_layers : int
        PQC layers; 10 gives the paper's 80 angle parameters.
    num_features : int
        Input features, split evenly over the qubits.
    num_classes : int
        Number of classes; at most ``Q`` (one observable per qubit).
    beta : float
        Softmax temperature of Eq. 12.
    pole_trainable : bool
        If False the pole stays at ``pole_init`` (the Fig. 1 QNN when the init
        is the z-axis).
    pole_init : list of float
        Initial ``(polar, azimuth)``.
    angle_init : str
        ``"uniform"``: angles drawn from ``U[0, angle_init_scale)``.
    angle_init_scale : float
        Upper bound of the uniform initialisation.
    encoder_layout : str
        Pixel-to-qubit assignment of the encoder, ``"row"`` or ``"column"``
        (see ``encode_features``).
    dtype : torch.dtype
        Real simulation dtype.
    """

    groups = ("pole", "angle")

    def __init__(
        self,
        num_qubits: int,
        num_layers: int,
        num_features: int,
        num_classes: int,
        beta: float,
        pole_trainable: bool,
        pole_init: list[float],
        angle_init: str,
        angle_init_scale: float,
        encoder_layout: str,
        dtype: torch.dtype,
    ):
        if num_classes > num_qubits:
            raise ValueError(
                f"{num_classes} classes need at least as many qubits (have {num_qubits})"
            )
        if angle_init != "uniform":
            raise ValueError(f"Unknown angle_init '{angle_init}'; supported: 'uniform'")
        if len(pole_init) != 2:
            raise ValueError("pole_init must hold (polar, azimuth)")
        self.num_qubits = num_qubits
        self.num_layers = num_layers
        self.num_features = num_features
        self.num_classes = num_classes
        self.beta = beta
        self.pole_trainable = pole_trainable
        self.pole_init = list(pole_init)
        self.angle_init_scale = angle_init_scale
        self.encoder_layout = encoder_layout
        self.dtype = dtype
        self.complex_dtype = complex_dtype_for(dtype)

    def group_sizes(self) -> dict[str, int]:
        """Return the parameter count of each group."""
        return {"pole": 2, "angle": self.num_layers * self.num_qubits * 2}

    def trainable_groups(self) -> tuple[str, ...]:
        """Return the groups that local training may update."""
        return self.groups if self.pole_trainable else ("angle",)

    def init_parameters(self, generator: torch.Generator) -> dict[str, torch.Tensor]:
        """Draw the initial global parameters."""
        angle = torch.rand(
            self.group_sizes()["angle"], generator=generator, dtype=self.dtype
        )
        return {
            "pole": torch.tensor(self.pole_init, dtype=self.dtype),
            "angle": angle * self.angle_init_scale,
        }

    def logits(
        self, parameters: dict[str, torch.Tensor], features: torch.Tensor
    ) -> torch.Tensor:
        """Return ``beta * <O_l>`` for ``l < num_classes``, shape ``(B, C)``."""
        state = encode_features(
            features.to(self.dtype),
            self.num_qubits,
            self.complex_dtype,
            self.encoder_layout,
        )
        angles = parameters["angle"].reshape(self.num_layers, self.num_qubits, 2)
        state = apply_pqc(state, angles)
        bloch = pauli_expectations(state)  # (B, Q, 3)
        observables = bloch @ pole_axis(parameters["pole"])  # <n . sigma> per qubit
        return self.beta * observables[:, : self.num_classes]

    def training_loss(
        self,
        parameters: dict[str, torch.Tensor],
        features: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Cross-entropy of the full sQNN (Algorithm 1)."""
        return functional.cross_entropy(self.logits(parameters, features), labels)


class SlimmableMLP:
    """Classical SlimFL stand-in: a two-width MLP ``F -> H (ReLU) -> C``.

    The paper's Classical SlimFL model is not specified (SlimFL [11] used
    MobileNet), so this parameter-matched model is our definition (fair-baseline
    plan, README). Groups, in transmission order:

    - ``narrow``: the 0.5x-width sub-network, hidden units ``0..h-1``
      (first-layer rows and biases, their output-layer columns) plus the output
      bias; message 1, decodable under poor channels (SlimFL's left half);
    - ``wide``: the remaining hidden units (rows, biases, output columns);
      message 2.

    The 1.0x model uses both groups; the 0.5x model uses ``narrow`` only.
    Local training follows SlimFL: the loss sums the 0.5x and 1.0x
    cross-entropies (``slimmable_joint``), or uses 1.0x only (``joint``).

    Parameters
    ----------
    num_features, num_classes : int
        Input and output dimensions.
    hidden_units : int
        Full-width hidden size ``H``.
    narrow_hidden_units : int
        Hidden units of the 0.5x sub-network.
    local_training : str
        ``"slimmable_joint"`` or ``"joint"``.
    dtype : torch.dtype
        Parameter dtype.
    """

    groups = ("narrow", "wide")

    def __init__(
        self,
        num_features: int,
        num_classes: int,
        hidden_units: int,
        narrow_hidden_units: int,
        local_training: str,
        dtype: torch.dtype,
    ):
        if not 0 < narrow_hidden_units < hidden_units:
            raise ValueError("Need 0 < narrow_hidden_units < hidden_units")
        if local_training not in ("slimmable_joint", "joint"):
            raise ValueError(
                f"local_training '{local_training}' is not valid for slim_mlp; "
                "use 'slimmable_joint' or 'joint'"
            )
        self.num_features = num_features
        self.num_classes = num_classes
        self.hidden_units = hidden_units
        self.narrow_hidden_units = narrow_hidden_units
        self.local_training = local_training
        self.dtype = dtype

    def _unit_sizes(self, units: int) -> int:
        return units * self.num_features + units + self.num_classes * units

    def group_sizes(self) -> dict[str, int]:
        """Return the parameter count of each group."""
        narrow = self._unit_sizes(self.narrow_hidden_units) + self.num_classes
        wide = self._unit_sizes(self.hidden_units - self.narrow_hidden_units)
        return {"narrow": narrow, "wide": wide}

    def trainable_groups(self) -> tuple[str, ...]:
        """Return the groups that local training may update."""
        return self.groups

    def _unpack(self, flat: torch.Tensor, units: int, with_output_bias: bool):
        f, c = self.num_features, self.num_classes
        weight_in = flat[: units * f].reshape(units, f)
        offset = units * f
        bias_in = flat[offset : offset + units]
        offset += units
        weight_out = flat[offset : offset + c * units].reshape(c, units)
        offset += c * units
        bias_out = flat[offset : offset + c] if with_output_bias else None
        return weight_in, bias_in, weight_out, bias_out

    def init_parameters(self, generator: torch.Generator) -> dict[str, torch.Tensor]:
        """Draw PyTorch-default (Kaiming-uniform) initial parameters."""
        bound_in = 1 / math.sqrt(self.num_features)
        bound_out = 1 / math.sqrt(self.hidden_units)

        def uniform(count: int, bound: float) -> torch.Tensor:
            return (
                torch.rand(count, generator=generator, dtype=self.dtype) * 2 - 1
            ) * bound

        def block(units: int, with_output_bias: bool) -> torch.Tensor:
            f, c = self.num_features, self.num_classes
            parts = [
                uniform(units * f, bound_in),
                uniform(units, bound_in),
                uniform(c * units, bound_out),
            ]
            if with_output_bias:
                parts.append(uniform(c, bound_out))
            return torch.cat(parts)

        return {
            "narrow": block(self.narrow_hidden_units, True),
            "wide": block(self.hidden_units - self.narrow_hidden_units, False),
        }

    def width_logits(
        self,
        parameters: dict[str, torch.Tensor],
        features: torch.Tensor,
        full_width: bool,
    ) -> torch.Tensor:
        """Return logits of the 1.0x (``full_width``) or 0.5x sub-network."""
        features = features.to(self.dtype)
        w_in, b_in, w_out, b_out = self._unpack(
            parameters["narrow"], self.narrow_hidden_units, True
        )
        logits = functional.relu(features @ w_in.T + b_in) @ w_out.T + b_out
        if full_width:
            wide_units = self.hidden_units - self.narrow_hidden_units
            w_in, b_in, w_out, _ = self._unpack(parameters["wide"], wide_units, False)
            logits = logits + functional.relu(features @ w_in.T + b_in) @ w_out.T
        return logits

    def logits(
        self, parameters: dict[str, torch.Tensor], features: torch.Tensor
    ) -> torch.Tensor:
        """Return the 1.0x-width logits, shape ``(B, C)``."""
        return self.width_logits(parameters, features, full_width=True)

    def training_loss(
        self,
        parameters: dict[str, torch.Tensor],
        features: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """SlimFL loss: 0.5x + 1.0x cross-entropy, or 1.0x only for ``joint``."""
        loss = functional.cross_entropy(self.logits(parameters, features), labels)
        if self.local_training == "slimmable_joint":
            narrow = self.width_logits(parameters, features, full_width=False)
            loss = loss + functional.cross_entropy(narrow, labels)
        return loss


class LinearSoftmax:
    """Softmax regression ``F -> C``: the simplest classical control.

    One group, ``all`` (``F * C + C`` parameters), so it is used with the
    single-message scheme only.
    """

    groups = ("all",)

    def __init__(self, num_features: int, num_classes: int, dtype: torch.dtype):
        self.num_features = num_features
        self.num_classes = num_classes
        self.dtype = dtype

    def group_sizes(self) -> dict[str, int]:
        """Return the parameter count of each group."""
        return {"all": self.num_features * self.num_classes + self.num_classes}

    def trainable_groups(self) -> tuple[str, ...]:
        """Return the groups that local training may update."""
        return self.groups

    def init_parameters(self, generator: torch.Generator) -> dict[str, torch.Tensor]:
        """Draw PyTorch-default (Kaiming-uniform) initial parameters."""
        bound = 1 / math.sqrt(self.num_features)
        count = self.group_sizes()["all"]
        return {
            "all": (torch.rand(count, generator=generator, dtype=self.dtype) * 2 - 1)
            * bound
        }

    def logits(
        self, parameters: dict[str, torch.Tensor], features: torch.Tensor
    ) -> torch.Tensor:
        """Return ``W x + b``, shape ``(B, C)``."""
        flat = parameters["all"]
        weight = flat[: self.num_features * self.num_classes].reshape(
            self.num_classes, self.num_features
        )
        bias = flat[self.num_features * self.num_classes :]
        return features.to(self.dtype) @ weight.T + bias

    def training_loss(
        self,
        parameters: dict[str, torch.Tensor],
        features: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Cross-entropy."""
        return functional.cross_entropy(self.logits(parameters, features), labels)


def build_model(
    model_cfg: dict,
    num_features: int,
    num_classes: int,
    dtype: torch.dtype,
    local_training: str | None = None,
):
    """Build the model named by ``model.kind``.

    Parameters
    ----------
    model_cfg : dict
        ``model`` section of the configuration.
    num_features, num_classes : int
        Data dimensions.
    dtype : torch.dtype
        Real dtype.
    local_training : str | None
        ``training.local_training``; required for ``slim_mlp``. Default value
        is None.

    Returns
    -------
    SlimmableQNN, SlimmableMLP or LinearSoftmax

    Raises
    ------
    ValueError
        If ``model.kind`` is unknown.
    """
    kind = model_cfg["kind"]
    if kind == "sqnn":
        return SlimmableQNN(
            num_qubits=model_cfg["num_qubits"],
            num_layers=model_cfg["num_layers"],
            num_features=num_features,
            num_classes=num_classes,
            beta=model_cfg["beta"],
            pole_trainable=model_cfg["pole_trainable"],
            pole_init=model_cfg["pole_init"],
            angle_init=model_cfg["angle_init"],
            angle_init_scale=model_cfg["angle_init_scale"],
            encoder_layout=model_cfg["encoder_layout"],
            dtype=dtype,
        )
    if kind == "slim_mlp":
        if local_training is None:
            raise ValueError("slim_mlp needs training.local_training")
        return SlimmableMLP(
            num_features=num_features,
            num_classes=num_classes,
            hidden_units=model_cfg["hidden_units"],
            narrow_hidden_units=model_cfg["narrow_hidden_units"],
            local_training=local_training,
            dtype=dtype,
        )
    if kind == "linear":
        return LinearSoftmax(num_features, num_classes, dtype)
    if kind == "dual_rail_sqnn":
        # Imported here so the gate-model runs do not need MerLin installed.
        from .models_merlin import DualRailSQNN

        return DualRailSQNN(
            num_qubits=model_cfg["num_qubits"],
            num_layers=model_cfg["num_layers"],
            num_features=num_features,
            num_classes=num_classes,
            beta=model_cfg["beta"],
            pole_trainable=model_cfg["pole_trainable"],
            pole_init=model_cfg["pole_init"],
            angle_init_scale=model_cfg["angle_init_scale"],
            encoding_scale=model_cfg["encoding_scale"],
            computation_space=model_cfg["computation_space"],
            dtype=dtype,
        )
    if kind == "pair_mixing_sqnn":
        from .models_merlin_mixing import PairMixingSQNN

        return PairMixingSQNN(
            num_qubits=model_cfg["num_qubits"],
            angle_blocks=model_cfg["angle_blocks"],
            num_features=num_features,
            num_classes=num_classes,
            beta=model_cfg["beta"],
            pole_trainable=model_cfg["pole_trainable"],
            pole_init=model_cfg["pole_init"],
            angle_init_scale=model_cfg["angle_init_scale"],
            encoding_scale=model_cfg["encoding_scale"],
            computation_space=model_cfg["computation_space"],
            dtype=dtype,
        )
    raise ValueError(
        f"Unknown model.kind '{kind}'; use 'sqnn', 'slim_mlp', 'linear', 'dual_rail_sqnn' or 'pair_mixing_sqnn'"
    )
