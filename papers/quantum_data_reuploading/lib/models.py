"""Quantum data re-uploading models (arXiv:2509.18530, Secs. 3 and 5).

Two circuits share the same readout ``f = w . r + b``, with ``r`` the Bloch
vector of the signal qubit after the last layer (Eq. 6):

* :class:`FullReuploadModel` uses an unrestricted ``exp(iH)`` unitary on signal
  and input at every layer (the circuit of Fig. 2a, used for classification).
* :class:`RestrictedReuploadModel` uses one single-qubit gate on the signal then
  a CNOT per layer (Fig. 3), for the one-parameter input family of Eq. (1).

Gradients come from autograd through the density-matrix simulation, which is
what the paper uses (Sec. 5, implementation details).
"""

from __future__ import annotations

import torch
from torch import nn

from .quantum import (
    bloch_vector,
    complex_dtype_for,
    restricted_layer,
    reupload_layer,
    signal_state_density,
    single_parameter_input_density,
)


def hermitian_from_real_parameters(
    parameters: torch.Tensor, dimension: int
) -> torch.Tensor:
    """Build a Hermitian matrix from ``dimension ** 2`` real parameters.

    The first ``dimension`` parameters are the diagonal; the rest are the real
    then imaginary parts of the strict upper triangle. A Hermitian matrix has
    exactly ``dimension ** 2`` real degrees of freedom.

    Parameters
    ----------
    parameters : torch.Tensor
        Real parameters of shape ``(dimension ** 2,)``.
    dimension : int
        Matrix size.

    Returns
    -------
    torch.Tensor
        Hermitian matrix of shape ``(dimension, dimension)``.

    Raises
    ------
    ValueError
        If the parameter count is not ``dimension ** 2``.
    """
    if parameters.numel() != dimension * dimension:
        raise ValueError(
            f"Expected {dimension * dimension} parameters, got {parameters.numel()}."
        )
    upper_rows, upper_cols = torch.triu_indices(
        dimension, dimension, offset=1, device=parameters.device
    )
    upper_count = upper_rows.numel()
    real = parameters[dimension : dimension + upper_count]
    imaginary = parameters[dimension + upper_count :]
    upper = torch.zeros(
        dimension,
        dimension,
        dtype=complex_dtype_for(parameters.dtype),
        device=parameters.device,
    )
    upper = upper.index_put((upper_rows, upper_cols), torch.complex(real, imaginary))
    diagonal = torch.diag(parameters[:dimension].to(upper.dtype))
    return upper + upper.conj().T + diagonal


def _unitary_from_parameters(parameters: torch.Tensor, dimension: int) -> torch.Tensor:
    return torch.linalg.matrix_exp(
        1j * hermitian_from_real_parameters(parameters, dimension)
    )


class _ReuploadModel(nn.Module):
    """Shared readout, initial state and parameter initialization."""

    def __init__(
        self,
        layers: int,
        parameters_per_layer: int,
        initial_state: str,
        dtype: torch.dtype,
    ):
        super().__init__()
        if layers < 1:
            raise ValueError(f"layers must be at least 1, got {layers}.")
        self.layers = layers
        self.initial_state = initial_state
        # N(0, 1) initialization, as in the paper's implementation details.
        self.layer_parameters = nn.Parameter(
            torch.randn(layers, parameters_per_layer, dtype=dtype)
        )
        self.readout_weights = nn.Parameter(torch.randn(3, dtype=dtype))
        self.readout_bias = nn.Parameter(torch.randn(1, dtype=dtype))

    def _readout(self, signal: torch.Tensor) -> torch.Tensor:
        return bloch_vector(signal) @ self.readout_weights + self.readout_bias

    def parameter_count(self) -> int:
        """Return the number of trainable real parameters."""
        return sum(parameter.numel() for parameter in self.parameters())


class FullReuploadModel(_ReuploadModel):
    """Unrestricted re-uploading circuit on one signal qubit.

    Parameters
    ----------
    input_dimension : int
        Dimension ``d = 2 ** n`` of the input register.
    layers : int
        Number of layers ``L``, which equals the number of input copies used.
    initial_state : str
        Signal-qubit start state, ``"zero"`` or ``"plus"``.
    dtype : torch.dtype
        Real dtype of the trainable parameters.
    """

    def __init__(
        self,
        input_dimension: int,
        layers: int,
        initial_state: str,
        dtype: torch.dtype,
    ):
        joint_dimension = 2 * input_dimension
        super().__init__(layers, joint_dimension**2, initial_state, dtype)
        self.joint_dimension = joint_dimension
        self.input_dimension = input_dimension

    def unitaries(self) -> list[torch.Tensor]:
        """Return the joint unitary ``exp(iH)`` of every layer."""
        return [
            _unitary_from_parameters(parameters, self.joint_dimension)
            for parameters in self.layer_parameters
        ]

    def forward(self, input_states: torch.Tensor) -> torch.Tensor:
        """Evaluate the model on a batch of input density matrices.

        Parameters
        ----------
        input_states : torch.Tensor
            Density matrices of shape ``(N, d, d)``.

        Returns
        -------
        torch.Tensor
            Real outputs of shape ``(N,)``.
        """
        signal = signal_state_density(
            self.initial_state,
            input_states.shape[0],
            self.readout_weights.dtype,
            input_states.device,
        )
        for unitary in self.unitaries():
            signal = reupload_layer(signal, input_states, unitary)
        return self._readout(signal)


class RestrictedReuploadModel(_ReuploadModel):
    """Restricted circuit of Fig. 3 for the input family of Eq. (1).

    Parameters
    ----------
    layers : int
        Number of layers ``L``.
    initial_state : str
        Signal-qubit start state, ``"zero"`` or ``"plus"``.
    dtype : torch.dtype
        Real dtype of the trainable parameters.
    """

    def __init__(self, layers: int, initial_state: str, dtype: torch.dtype):
        super().__init__(layers, 4, initial_state, dtype)

    def forward(self, lambdas: torch.Tensor) -> torch.Tensor:
        """Evaluate the model on ``lambda`` values.

        Parameters
        ----------
        lambdas : torch.Tensor
            Points in ``[-1, 1]`` of shape ``(N,)``.

        Returns
        -------
        torch.Tensor
            Real outputs of shape ``(N,)``.
        """
        input_states = single_parameter_input_density(lambdas)
        signal = signal_state_density(
            self.initial_state,
            lambdas.shape[0],
            self.readout_weights.dtype,
            lambdas.device,
        )
        for parameters in self.layer_parameters:
            signal = restricted_layer(
                signal, input_states, _unitary_from_parameters(parameters, 2)
            )
        return self._readout(signal)


def build_model(
    cfg: dict, input_dimension: int | None, dtype: torch.dtype
) -> _ReuploadModel:
    """Build the model named in ``cfg["model"]``.

    Parameters
    ----------
    cfg : dict
        Resolved configuration with ``model.name``, ``model.layers`` and
        ``model.initial_state``.
    input_dimension : int | None
        Input register dimension for the full model; ignored by the restricted
        model.
    dtype : torch.dtype
        Real dtype of the trainable parameters.

    Returns
    -------
    nn.Module
        The initialized model.

    Raises
    ------
    KeyError
        If a model key is missing.
    ValueError
        If the model name is unknown.
    """
    model_cfg = cfg["model"]
    missing = [
        key for key in ("name", "layers", "initial_state") if key not in model_cfg
    ]
    if missing:
        raise KeyError(f"Config section 'model' is missing required keys: {missing}")
    layers = int(model_cfg["layers"])
    initial_state = model_cfg["initial_state"]
    if model_cfg["name"] == "full_reupload":
        if input_dimension is None:
            raise ValueError("The full re-upload model needs an input dimension.")
        return FullReuploadModel(input_dimension, layers, initial_state, dtype)
    if model_cfg["name"] == "restricted_su2_cnot":
        return RestrictedReuploadModel(layers, initial_state, dtype)
    if model_cfg["name"] == "classical_mlp":
        if input_dimension is None:
            raise ValueError("The classical MLP needs the input dimension of the task.")
        from .classical import ClassicalMLP

        return ClassicalMLP(input_dimension, layers, dtype)
    if model_cfg["name"] == "merlin_dual_rail":
        if input_dimension != 2:
            raise ValueError(
                "merlin_dual_rail takes single-qubit inputs (dimension 2), got "
                f"{input_dimension}."
            )
        if initial_state != "zero":
            raise ValueError(
                "merlin_dual_rail starts the signal photon in rail 0 ('zero')."
            )
        from .photonic_merlin import DualRailMerlinModel

        return DualRailMerlinModel(layers, dtype)
    raise ValueError(f"Unknown model name {model_cfg['name']!r}.")
