"""Statevector simulation of the quantum circuit Born machine (paper Sec. II A).

Circuit (paper Fig. 1): rotation layers ``l = 0 .. d`` separated by ``d`` layers of
fixed CNOT gates. Every rotation is ``U = Rz(t1) Rx(t2) Rz(t3)`` (``Rz`` applied first
in time). The leading ``Rz`` of layer 0 acts on ``|0>`` and the trailing ``Rz`` of the
last layer precedes a computational-basis measurement, so both are omitted
(footnote 46), giving ``(3d + 1) n`` parameters: 279 for ``n = 9, d = 10``.

Parameter layout of the flat vector ``theta`` (length ``(3d + 1) n``):
``[layer 0: n x (t1, t2)] [layers 1..d-1: n x (t1, t2, t3) each] [layer d: n x (t2, t3)]``.

Basis convention: qubit 0 is the most significant bit of the basis-state index
(see ``lib/data.py``).
"""

from __future__ import annotations

import numpy as np
import torch


def cnot_layer_source_index(
    num_qubits: int, pairs: list[tuple[int, int]]
) -> np.ndarray:
    """Gather index implementing a sequence of CNOT gates on a state vector.

    The returned array ``source`` satisfies ``new_state = state[source]``. A CNOT is
    its own inverse permutation of basis states: ``new[x] = old[x xor (bit_c(x) << shift_t)]``.
    Gates are applied in the order given.
    """
    states = np.arange(2**num_qubits)
    source = states.copy()
    for control, target in pairs:
        control_bit = (states >> (num_qubits - 1 - control)) & 1
        gate_source = states ^ (control_bit << (num_qubits - 1 - target))
        source = source[gate_source]
    return source


def _phase(angle: torch.Tensor) -> torch.Tensor:
    return torch.complex(torch.cos(angle), torch.sin(angle))


def rotation_unitaries(angles: torch.Tensor) -> torch.Tensor:
    """Matrices ``Rz(a) Rx(b) Rz(c)`` for angles of shape ``(..., 3)`` as ``(..., 2, 2)``.

    ``Rz(t) = diag(exp(-i t/2), exp(i t/2))`` and ``Rx(t) = exp(-i t X/2)``.
    """
    a, b, c = angles[..., 0], angles[..., 1], angles[..., 2]
    cos_half, sin_half = torch.cos(b / 2), torch.sin(b / 2)
    m00 = _phase(-(a + c) / 2) * cos_half
    m01 = -1j * _phase(-(a - c) / 2) * sin_half
    m10 = -1j * _phase((a - c) / 2) * sin_half
    m11 = _phase((a + c) / 2) * cos_half
    return torch.stack(
        [torch.stack([m00, m01], dim=-1), torch.stack([m10, m11], dim=-1)], dim=-2
    )


class QcbmCircuit:
    """Parametrized QCBM circuit evaluated on batches of parameter vectors.

    Parameters
    ----------
    num_qubits : int
        Number of qubits ``n``.
    depth : int
        Circuit depth ``d >= 1`` (number of CNOT layers).
    cnot_pairs : list of tuple
        Directed ``(control, target)`` bonds applied in every CNOT layer.
    dtype : torch.dtype
        Real dtype of the parameters; the state uses the matching complex dtype.
    device : str
        Torch device. Default value is ``"cpu"`` (complex128 is not supported on MPS).
    """

    def __init__(
        self,
        num_qubits: int,
        depth: int,
        cnot_pairs: list[tuple[int, int]],
        dtype: torch.dtype = torch.float64,
        device: str = "cpu",
    ) -> None:
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        self.num_qubits = num_qubits
        self.depth = depth
        self.cnot_pairs = list(cnot_pairs)
        self.dtype = dtype
        self.complex_dtype = (
            torch.complex128 if dtype == torch.float64 else torch.complex64
        )
        self.device = torch.device(device)
        self.num_parameters = num_qubits * (3 * depth + 1)
        self.num_states = 2**num_qubits
        self._source = torch.as_tensor(
            cnot_layer_source_index(num_qubits, self.cnot_pairs), device=self.device
        )

    def layer_of_parameter(self) -> np.ndarray:
        """Rotation-layer index (0 .. d) of every entry of the flat parameter vector."""
        n, d = self.num_qubits, self.depth
        layers = [np.zeros(2 * n, dtype=int)]
        layers += [np.full(3 * n, layer, dtype=int) for layer in range(1, d)]
        layers += [np.full(2 * n, d, dtype=int)]
        return np.concatenate(layers)

    def _angles(self, theta: torch.Tensor) -> torch.Tensor:
        """Expand flat parameters ``(B, P)`` to angles ``(B, d + 1, n, 3)`` with omitted angles zero."""
        n, d = self.num_qubits, self.depth
        batch = theta.shape[0]
        first = theta[:, : 2 * n].reshape(batch, n, 2)
        middle = theta[:, 2 * n : 2 * n + 3 * n * (d - 1)].reshape(batch, d - 1, n, 3)
        last = theta[:, theta.shape[1] - 2 * n :].reshape(batch, n, 2)
        zero = theta.new_zeros(batch, n, 1)
        first_full = torch.cat([first, zero], dim=-1)
        last_full = torch.cat([zero, last], dim=-1)
        return torch.cat([first_full[:, None], middle, last_full[:, None]], dim=1)

    def _apply_single_qubit(
        self, state: torch.Tensor, gate: torch.Tensor, qubit: int
    ) -> torch.Tensor:
        batch = state.shape[0]
        left = 2**qubit
        right = 2 ** (self.num_qubits - 1 - qubit)
        view = state.reshape(batch, left, 2, right)
        return torch.einsum("bij,bljr->blir", gate, view).reshape(
            batch, self.num_states
        )

    def probabilities(self, theta: torch.Tensor) -> torch.Tensor:
        """Output distribution ``p_theta(x) = |<x|psi_theta>|^2`` for a batch of parameters.

        Parameters
        ----------
        theta : torch.Tensor
            Parameters of shape ``(B, num_parameters)``.

        Returns
        -------
        torch.Tensor
            Probabilities of shape ``(B, 2**n)``.
        """
        theta = theta.to(device=self.device, dtype=self.dtype)
        unitaries = rotation_unitaries(self._angles(theta)).to(self.complex_dtype)
        state = torch.zeros(
            theta.shape[0],
            self.num_states,
            dtype=self.complex_dtype,
            device=self.device,
        )
        state[:, 0] = 1.0
        for layer in range(self.depth + 1):
            if layer > 0:
                state = state[:, self._source]
            for qubit in range(self.num_qubits):
                state = self._apply_single_qubit(
                    state, unitaries[:, layer, qubit], qubit
                )
        return state.real**2 + state.imag**2

    def initial_parameters(
        self, rng: np.random.Generator, initialization: str
    ) -> np.ndarray:
        """Initial parameter vector.

        The paper does not state the initialization; the reference code draws
        uniformly from ``[0, 2 pi)`` (``uniform_0_2pi``).
        """
        if initialization != "uniform_0_2pi":
            raise ValueError(f"Unknown initialization {initialization!r}")
        return rng.uniform(0.0, 2.0 * np.pi, size=self.num_parameters)
