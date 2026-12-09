"""Regression networks used as the conditional model of the imputer.

Paper Sec. III F: the classical reference is ``d -> 128 -> 128 -> 128 -> 128
-> 1``; the hybrid model replaces the two central layers by an n-qubit QNN,
``d -> 128 -> n -> n -> 128 -> 1``, with ReLU and tanh activations.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .circuit import (
    butterfly_layers,
    local_z_expectations,
    sample_z_expectations,
    validate_qubit_count,
)
from .gradients import SHIFT_TERMS, parallel_shift_derivative

CENTRAL_KINDS = (
    "butterfly_qnn",
    "dense",
    "givens_butterfly",
    "none",
    "merlin_butterfly",
)


class ButterflyQNNLayer(nn.Module):
    """Magic-state input, RY(2*pi*x) encoding, Butterfly RBS gates, <Z_i> readout.

    Parameters
    ----------
    n_qubits : int
        Number of qubits; also the input and output width.
    n_active_layers : int
        Number of Butterfly layers applied, counted from the first. Layer-wise
        training uses ``log2(n) - 1`` (two independent n/2-qubit circuits) and
        then ``log2(n)``.
    angle_init_scale : float
        Angles are drawn uniformly from ``[-scale, scale]``.
    shots : int | None
        Number of shots per circuit for finite-shot estimates. If None, exact
        expectation values are used. Default value is None.
    depolarizing_probability : float
        Two-qubit depolarising probability per RBS gate. Default value is 0.0.
    """

    def __init__(
        self,
        n_qubits: int,
        n_active_layers: int,
        angle_init_scale: float,
        shots: int | None = None,
        depolarizing_probability: float = 0.0,
    ) -> None:
        super().__init__()
        validate_qubit_count(n_qubits)
        self.n_qubits = n_qubits
        self.max_layers = int(math.log2(n_qubits))
        if not 0 <= n_active_layers <= self.max_layers:
            raise ValueError(
                f"n_active_layers must be in [0, {self.max_layers}], got {n_active_layers}"
            )
        self.angle_init_scale = angle_init_scale
        self.shots = shots
        self.depolarizing_probability = depolarizing_probability
        self.layer_angles = nn.ParameterList()
        for _ in range(n_active_layers):
            self.add_layer(identity=False)
        # "autograd" or "parallel_shift_last_layer"; see forward().
        self.gradient_method = "autograd"
        self.circuit_evaluations = 0
        self._sampling_generator = torch.Generator()

    def add_layer(self, identity: bool) -> None:
        """Append the next Butterfly layer.

        Parameters
        ----------
        identity : bool
            If True, the angles start at zero, where RBS is the identity, so
            the network function is unchanged when the layer is added.
        """
        if len(self.layer_angles) >= self.max_layers:
            raise ValueError("all Butterfly layers are already present")
        if identity:
            angles = torch.zeros(self.n_qubits // 2)
        else:
            angles = (
                torch.rand(self.n_qubits // 2) * 2.0 - 1.0
            ) * self.angle_init_scale
        reference = next(iter(self.layer_angles), None)
        if reference is not None:
            angles = angles.to(reference.device, reference.dtype)
        self.layer_angles.append(nn.Parameter(angles))

    def seed_sampling(self, seed: int) -> None:
        """Seed the generator used for finite-shot sampling."""
        self._sampling_generator.manual_seed(seed)

    def _measure(
        self, inputs: torch.Tensor, angles: list[torch.Tensor]
    ) -> torch.Tensor:
        """Run one circuit per sample and return (possibly sampled) <Z_i>."""
        self.circuit_evaluations += 1
        expectations = local_z_expectations(
            inputs, angles, self.depolarizing_probability
        )
        if self.shots is None:
            return expectations
        return sample_z_expectations(expectations, self.shots, self._sampling_generator)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return per-qubit ``<Z_i>``, shape ``(batch, n_qubits)``.

        With ``gradient_method == "parallel_shift_last_layer"`` in training
        mode, the circuit is treated as a black box: the last layer's gradient
        comes from the four simultaneous shifts of Eq. 7 and no gradient
        reaches earlier layers or the inputs. Each ``<Z_i>`` depends on one
        gate of the last layer only, so Eq. 7 gives the exact derivative with
        respect to that gate's angle.
        """
        angles = list(self.layer_angles)
        if self.gradient_method == "autograd" or not self.training:
            if self.shots is not None and self.training:
                raise ValueError(
                    "finite shots need gradient_method parallel_shift_last_layer"
                )
            return self._measure(inputs, angles)
        if self.gradient_method != "parallel_shift_last_layer":
            raise ValueError(f"unknown gradient_method: {self.gradient_method}")
        if not angles:
            raise ValueError("parallel shift needs at least one Butterfly layer")

        last_index = len(angles) - 1
        with torch.no_grad():
            detached = [angle.detach() for angle in angles]
            outputs = self._measure(inputs, detached)
            derivative = parallel_shift_derivative(
                lambda shifted: self._measure(inputs, shifted), detached, last_index
            )
        gate_of_qubit = torch.empty(
            self.n_qubits, dtype=torch.long, device=inputs.device
        )
        for gate_index, pair in enumerate(butterfly_layers(self.n_qubits)[last_index]):
            gate_of_qubit[list(pair)] = gate_index
        angle_per_qubit = angles[last_index][gate_of_qubit]
        # Value equals `outputs`; the gradient with respect to the last-layer
        # angles equals the chain rule with the shift-rule derivative.
        return outputs + derivative * (angle_per_qubit - angle_per_qubit.detach())


class GivensButterflyLayer(nn.Module):
    """Classical orthogonal Butterfly of Givens rotations on an n-vector.

    Parameter-matched classical control (not in the paper): the same pairing
    and the same ``(n/2) log2(n)`` angles as the quantum layer, acting on the
    n activations instead of on a quantum state.

    Parameters
    ----------
    width : int
        Vector length (power of two, at least 4).
    angle_init_scale : float
        Angles are drawn uniformly from ``[-scale, scale]``.
    """

    def __init__(self, width: int, angle_init_scale: float) -> None:
        super().__init__()
        self.pairs_per_layer = butterfly_layers(width)
        self.layer_angles = nn.ParameterList(
            nn.Parameter((torch.rand(width // 2) * 2.0 - 1.0) * angle_init_scale)
            for _ in self.pairs_per_layer
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Rotate the activations, shape ``(batch, width)``."""
        outputs = inputs
        for pairs, angles in zip(self.pairs_per_layer, self.layer_angles):
            first = torch.tensor([pair[0] for pair in pairs], device=inputs.device)
            second = torch.tensor([pair[1] for pair in pairs], device=inputs.device)
            cos, sin = torch.cos(angles), torch.sin(angles)
            rotated = outputs.clone()
            rotated[:, first] = cos * outputs[:, first] - sin * outputs[:, second]
            rotated[:, second] = sin * outputs[:, first] + cos * outputs[:, second]
            outputs = rotated
        return outputs


class ImputationRegressor(nn.Module):
    """``d -> outer -> central_width -> [central] -> outer -> 1`` regressor.

    Parameters
    ----------
    n_features : int
        Number of input features ``d``.
    outer_width : int
        Width of the first and last hidden layers (128 in the paper).
    central_width : int
        Width ``n`` of the two central layers.
    central : str
        ``"butterfly_qnn"`` (paper hybrid), ``"dense"`` (paper classical
        network, ``Linear(n, n)`` + tanh), ``"givens_butterfly"``
        (parameter-matched classical control), ``"none"`` (central layer
        removed) or ``"merlin_butterfly"`` (photonic MerLin adaptation,
        :class:`lib.models_merlin.PhotonicButterflyLayer`; not the paper's
        model).
    qnn : dict | None
        Options of :class:`ButterflyQNNLayer` (``n_active_layers``,
        ``angle_init_scale``, ``shots``, ``depolarizing_probability``).
        Required for ``"butterfly_qnn"``; ``angle_init_scale`` is also
        required for ``"givens_butterfly"``. Default value is None.
    photonic : dict | None
        Options of the photonic layer (``input_state``,
        ``computation_space``, ``encoding_scale``). Required for
        ``"merlin_butterfly"``. Default value is None.
    """

    def __init__(
        self,
        n_features: int,
        outer_width: int,
        central_width: int,
        central: str,
        qnn: dict | None = None,
        photonic: dict | None = None,
    ) -> None:
        super().__init__()
        if central not in CENTRAL_KINDS:
            raise ValueError(f"central must be one of {CENTRAL_KINDS}, got {central!r}")
        self.central_kind = central
        # tanh bounds the encoded value x in [-1, 1] before RY(2*pi*x).
        self.encoder = nn.Sequential(
            nn.Linear(n_features, outer_width),
            nn.ReLU(),
            nn.Linear(outer_width, central_width),
            nn.Tanh(),
        )
        if central == "butterfly_qnn":
            if qnn is None:
                raise ValueError("central 'butterfly_qnn' requires the qnn options")
            self.central = ButterflyQNNLayer(
                n_qubits=central_width,
                n_active_layers=qnn["n_active_layers"],
                angle_init_scale=qnn["angle_init_scale"],
                shots=qnn["shots"],
                depolarizing_probability=qnn["depolarizing_probability"],
            )
        elif central == "dense":
            self.central = nn.Sequential(
                nn.Linear(central_width, central_width), nn.Tanh()
            )
        elif central == "givens_butterfly":
            if qnn is None:
                raise ValueError("central 'givens_butterfly' requires angle_init_scale")
            self.central = GivensButterflyLayer(central_width, qnn["angle_init_scale"])
        elif central == "merlin_butterfly":
            if photonic is None:
                raise ValueError(
                    "central 'merlin_butterfly' requires the photonic options"
                )
            # Imported here so the reproduction does not need MerLin installed.
            from .models_merlin import PhotonicButterflyLayer

            self.central = PhotonicButterflyLayer(
                n_modes=central_width,
                input_state=photonic["input_state"],
                computation_space=photonic["computation_space"],
                encoding_scale=photonic["encoding_scale"],
            )
        else:
            self.central = nn.Identity()
        self.head = nn.Sequential(
            nn.Linear(central_width, outer_width),
            nn.ReLU(),
            nn.Linear(outer_width, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Predict the target feature, shape ``(batch,)``."""
        return self.head(self.central(self.encoder(features))).squeeze(-1)

    def central_parameter_count(self) -> int:
        """Number of trainable parameters of the central layer."""
        return sum(parameter.numel() for parameter in self.central.parameters())


def build_regressor(n_features: int, model_cfg: dict) -> ImputationRegressor:
    """Build a regressor from the ``model`` block of a method config.

    Parameters
    ----------
    n_features : int
        Number of input features.
    model_cfg : dict
        Keys ``outer_width``, ``central_width``, ``central`` and, when the
        central layer needs them, ``qnn`` or ``photonic``.

    Returns
    -------
    ImputationRegressor
        The untrained network.
    """
    return ImputationRegressor(
        n_features=n_features,
        outer_width=model_cfg["outer_width"],
        central_width=model_cfg["central_width"],
        central=model_cfg["central"],
        qnn=model_cfg.get("qnn"),
        photonic=model_cfg.get("photonic"),
    )


__all__ = [
    "SHIFT_TERMS",
    "ButterflyQNNLayer",
    "GivensButterflyLayer",
    "ImputationRegressor",
    "build_regressor",
]
