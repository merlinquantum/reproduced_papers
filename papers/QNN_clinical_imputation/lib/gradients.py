"""Parameter-shift gradient estimators for Butterfly layers (paper Sec. II C).

Eq. 6 is the four-term shift rule of one RBS angle. Eq. 7 applies the same
four shifts to every angle of one Butterfly layer at once. Both are written
here for an arbitrary ``evaluate(layer_angles)`` function that returns one
value per measured observable, so the same code serves the full statevector
and the fast single-qubit-readout simulator.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

# Shifts and weights of Eq. 6: df/dtheta = [f(+pi/4) - f(-pi/4)]
#   - (sqrt(2) - 1)/2 * [f(+pi/2) - f(-pi/2)].
SHIFT_TERMS = (
    (math.pi / 4.0, 1.0),
    (-math.pi / 4.0, -1.0),
    (math.pi / 2.0, -(math.sqrt(2.0) - 1.0) / 2.0),
    (-math.pi / 2.0, (math.sqrt(2.0) - 1.0) / 2.0),
)
CIRCUITS_PER_SHIFT_RULE = len(SHIFT_TERMS)

Evaluator = Callable[[list[torch.Tensor]], torch.Tensor]


def per_parameter_shift_jacobian(
    evaluate: Evaluator, layer_angles: list[torch.Tensor], layer_index: int
) -> torch.Tensor:
    """Differentiate every output with respect to every angle of one layer.

    Uses Eq. 6 once per angle, i.e. ``4 * n_gates`` circuit evaluations.

    Parameters
    ----------
    evaluate : Callable[[list[torch.Tensor]], torch.Tensor]
        Maps layer angles to outputs of shape ``(batch, n_outputs)``.
    layer_angles : list[torch.Tensor]
        Angles of all applied layers.
    layer_index : int
        Layer whose angles are differentiated.

    Returns
    -------
    torch.Tensor
        Jacobian of shape ``(batch, n_outputs, n_gates)``.
    """
    base = layer_angles[layer_index]
    columns = []
    for gate_index in range(base.shape[0]):
        derivative = 0.0
        for shift, weight in SHIFT_TERMS:
            shifted = base.clone()
            shifted[gate_index] += shift
            angles = list(layer_angles)
            angles[layer_index] = shifted
            derivative = derivative + weight * evaluate(angles)
        columns.append(derivative)
    return torch.stack(columns, dim=-1)


def parallel_shift_derivative(
    evaluate: Evaluator, layer_angles: list[torch.Tensor], layer_index: int
) -> torch.Tensor:
    """Apply the simultaneous shift of Eq. 7 to one layer.

    All angles of the layer are shifted together, so only four circuit
    evaluations are used. For an output that depends on a single gate of the
    layer, the result is the derivative with respect to that gate's angle.

    Parameters
    ----------
    evaluate : Callable[[list[torch.Tensor]], torch.Tensor]
        Maps layer angles to outputs of shape ``(batch, n_outputs)``.
    layer_angles : list[torch.Tensor]
        Angles of all applied layers.
    layer_index : int
        Layer whose angles are shifted.

    Returns
    -------
    torch.Tensor
        Shape ``(batch, n_outputs)``.
    """
    derivative = 0.0
    for shift, weight in SHIFT_TERMS:
        angles = list(layer_angles)
        angles[layer_index] = layer_angles[layer_index] + shift
        derivative = derivative + weight * evaluate(angles)
    return derivative


def circuit_counts(n_qubits: int) -> dict[str, int]:
    """Count distinct shifted circuits per optimisation step (paper Table I).

    Parameters
    ----------
    n_qubits : int
        Number of qubits of the Butterfly circuit.

    Returns
    -------
    dict[str, int]
        ``parameters``: number of angles; ``per_parameter_shift``: Eq. 6 for
        every angle; ``parallel_shift_all_layers``: Eq. 7 for every layer;
        ``parallel_shift_last_layer``: Eq. 7 for the coupling layer only, as
        in layer-wise training.
    """
    n_layers = int(math.log2(n_qubits))
    n_parameters = (n_qubits // 2) * n_layers
    return {
        "parameters": n_parameters,
        "per_parameter_shift": CIRCUITS_PER_SHIFT_RULE * n_parameters,
        "parallel_shift_all_layers": CIRCUITS_PER_SHIFT_RULE * n_layers,
        "parallel_shift_last_layer": CIRCUITS_PER_SHIFT_RULE,
    }
