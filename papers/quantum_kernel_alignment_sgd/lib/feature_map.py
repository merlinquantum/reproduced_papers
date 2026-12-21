"""Statevector simulation of the covariant feature map.

Circuit (released code of the paper, ``utils/drifting_covariant_feature_map.py``,
and Glick et al., arXiv:2105.03406)::

    |psi(x, a)> = prod_k [Rx(-2 x_{2k}) Rz(-2 x_{2k+1})]_k
                  prod_{(k,l) in E} CZ(k,l)
                  prod_k Ry(a)_k |0...0>

with one shared ``Ry`` angle ``a``. The paper's text writes CNOT for the
entangler; the dataset was generated for the CZ graph state, and CNOT is kept
as a control variant.
"""

from __future__ import annotations

import torch

ENTANGLER_GATES = ("cz", "cnot")


class CovariantFeatureMap:
    """Prepare covariant feature-map states as dense statevectors.

    Qubit 0 is the most significant bit of the basis index.

    Parameters
    ----------
    num_qubits : int
        Number of qubits; samples carry ``2 * num_qubits`` features.
    entangler_map : list of list of int
        Qubit pairs, applied in the listed order.
    entangler_gate : str
        ``"cz"`` or ``"cnot"`` (first qubit of a pair is the control).
    device : torch.device or str
        Device holding the statevectors.
    real_dtype : torch.dtype
        ``torch.float64`` or ``torch.float32``; states use the matching
        complex dtype.

    Raises
    ------
    ValueError
        If the gate name is unknown or a qubit index is out of range.
    """

    def __init__(self, num_qubits, entangler_map, entangler_gate, device, real_dtype):
        if entangler_gate not in ENTANGLER_GATES:
            raise ValueError(
                f"Unknown entangler gate {entangler_gate!r}; expected {ENTANGLER_GATES}"
            )
        self.num_qubits = num_qubits
        self.dimension = 2**num_qubits
        self.device = torch.device(device)
        self.real_dtype = real_dtype
        self.complex_dtype = (
            torch.complex128 if real_dtype == torch.float64 else torch.complex64
        )
        # The entangling layer maps basis state |i> to phase[i] |image[i]>.
        image = torch.arange(self.dimension)
        phase = torch.ones(self.dimension, dtype=real_dtype)
        for first, second in entangler_map:
            if not (0 <= first < num_qubits and 0 <= second < num_qubits):
                raise ValueError(f"Entangler pair {(first, second)} is out of range")
            first_bit = (image >> (num_qubits - 1 - first)) & 1
            second_mask = 1 << (num_qubits - 1 - second)
            if entangler_gate == "cz":
                second_bit = (image & second_mask) != 0
                phase = torch.where(first_bit.bool() & second_bit, -phase, phase)
            else:
                image = torch.where(first_bit.bool(), image ^ second_mask, image)
        self._entangler_image = image.to(self.device)
        self._entangler_phase = phase.to(self.device)

    def states(self, features: torch.Tensor, ry_angles: torch.Tensor) -> torch.Tensor:
        """Return the feature-map states of a batch of samples.

        Parameters
        ----------
        features : torch.Tensor
            Real tensor of shape ``(batch, 2 * num_qubits)``.
        ry_angles : torch.Tensor
            Real tensor of shape ``(batch,)``: the shared ``Ry`` angle of each
            sample.

        Returns
        -------
        torch.Tensor
            Complex tensor of shape ``(batch, 2 ** num_qubits)``.
        """
        features = features.to(self.device, self.real_dtype)
        ry_angles = ry_angles.to(self.device, self.real_dtype)
        batch = features.shape[0]
        if features.shape != (batch, 2 * self.num_qubits):
            raise ValueError(
                f"Expected features of shape (batch, {2 * self.num_qubits}), "
                f"got {tuple(features.shape)}"
            )

        # Ry(a)|0> = cos(a/2)|0> + sin(a/2)|1> on every qubit: a product state.
        single_qubit = torch.stack(
            (torch.cos(ry_angles / 2), torch.sin(ry_angles / 2)), dim=1
        )
        state = torch.ones(batch, 1, dtype=self.real_dtype, device=self.device)
        for _ in range(self.num_qubits):
            state = (state[:, :, None] * single_qubit[:, None, :]).reshape(batch, -1)

        entangled = torch.empty_like(state)
        entangled[:, self._entangler_image] = state * self._entangler_phase
        state = entangled.to(self.complex_dtype)

        for qubit in range(self.num_qubits):
            rx_half_angle = features[:, 2 * qubit]
            rz_half_angle = features[:, 2 * qubit + 1]
            # Rz(-2 z) = diag(e^{iz}, e^{-iz}); Rx(-2 x) = [[cos x, i sin x],
            # [i sin x, cos x]]. Rz acts first, so the qubit gate is Rx @ Rz.
            cos_x = torch.cos(rx_half_angle).to(self.complex_dtype)
            i_sin_x = 1j * torch.sin(rx_half_angle).to(self.complex_dtype)
            phase_zero = torch.exp(1j * rz_half_angle.to(self.complex_dtype))
            phase_one = phase_zero.conj()
            gate = torch.stack(
                (
                    torch.stack((cos_x * phase_zero, i_sin_x * phase_one), dim=1),
                    torch.stack((i_sin_x * phase_zero, cos_x * phase_one), dim=1),
                ),
                dim=1,
            )
            state = state.reshape(batch, 2**qubit, 2, -1)
            state = torch.einsum("bij,bajc->baic", gate, state)
        return state.reshape(batch, self.dimension)
