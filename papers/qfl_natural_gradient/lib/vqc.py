"""Torch statevector simulator of the paper's VQC and its Fubini-Study metric.

Circuit (Fig. 2 of arXiv:2209.00564v1): tensor-product encoding
``RY(pi/2 x_i)|0>`` on every qubit, then ``num_layers`` repeated PQC layers.
One PQC layer is a CNOT chain ``W_l`` followed by trainable ``RX``, ``RY`` and
``RZ`` rotations on every qubit. Each rotation family acts on different qubits
and is one parametrised block ``V`` in the paper's Eq. 5, so the block-diagonal
metric (Eqs. 6-10) has one ``U x U`` block per (layer, rotation family).

Conventions
-----------
* Qubit 0 is the most significant bit of the basis index.
* ``theta`` has shape ``(num_layers, 3, num_qubits)``; axis 1 is ``RX, RY, RZ``.
* A rotation ``R_P(a) = exp(-i a P / 2)`` has generator ``H = P / 2``, so the
  metric block is ``(1/4) (<P_i P_j> - <P_i><P_j>)`` (Stokes et al., 2020). The
  paper's Eqs. 8-9 omit the factor 1/4; it is exposed as ``metric_scale`` and
  is equivalent to a rescaling of the learning rate.
"""

from __future__ import annotations

import math

import torch

_FAMILIES = ("x", "y", "z")


def _single_qubit_gate(kind: str, angle: torch.Tensor, complex_dtype: torch.dtype):
    """2x2 matrix of ``exp(-i angle P / 2)`` for ``P`` in X, Y, Z."""
    half = angle / 2
    cos, sin = torch.cos(half), torch.sin(half)
    zero = torch.zeros_like(cos)
    if kind == "x":
        rows = [[cos + 0j, -1j * sin], [-1j * sin, cos + 0j]]
    elif kind == "y":
        rows = [[cos + 0j, -sin + 0j], [sin + 0j, cos + 0j]]
    elif kind == "z":
        rows = [[torch.exp(-1j * half), zero + 0j], [zero + 0j, torch.exp(1j * half)]]
    else:
        raise ValueError(f"Unknown rotation family '{kind}'")
    return torch.stack([torch.stack(row) for row in rows]).to(complex_dtype)


class VQCSimulator:
    """Exact statevector simulation of the paper's VQC.

    Parameters
    ----------
    num_qubits : int
        Number of qubits ``U``; also the number of encoded input features.
    num_layers : int
        Number of repeated PQC layers (the VQC depth).
    num_classes : int
        Classes read from the expectation values ``<Z_c>``, ``c < num_classes``.
    readout_scale : float
        Fixed factor from ``<Z_c>`` to the logits of the cross-entropy loss.
    dtype : torch.dtype
        Real dtype (``float32`` or ``float64``); the complex dtype follows.
    device : str
        Torch device string.

    Raises
    ------
    ValueError
        If there are fewer qubits than classes or the dtype is unsupported.
    """

    def __init__(
        self,
        num_qubits: int,
        num_layers: int,
        num_classes: int,
        readout_scale: float,
        dtype: torch.dtype,
        device: str = "cpu",
    ) -> None:
        if num_qubits < num_classes:
            raise ValueError("Need at least one qubit per class for the Z readout")
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("VQCSimulator supports float32 and float64 only")
        self.num_qubits = num_qubits
        self.num_layers = num_layers
        self.num_classes = num_classes
        self.readout_scale = readout_scale
        self.real_dtype = dtype
        self.complex_dtype = (
            torch.complex64 if dtype == torch.float32 else torch.complex128
        )
        self.device = torch.device(device)
        self.dim = 2**num_qubits

        basis = torch.arange(self.dim, device=self.device)
        shifts = torch.arange(num_qubits - 1, -1, -1, device=self.device)
        self._bits = (basis[None, :] >> shifts[:, None]) & 1  # (U, D)
        self._flip = torch.stack(
            [basis ^ (1 << (num_qubits - 1 - qubit)) for qubit in range(num_qubits)]
        )  # (U, D): basis index with qubit's bit flipped
        self._z_signs = (1 - 2 * self._bits).T.to(self.real_dtype)  # (D, U)
        self._cnot_chain = self._build_cnot_chain(basis)

    @property
    def num_parameters(self) -> int:
        """Number of trainable angles, ``3 * num_layers * num_qubits``."""
        return 3 * self.num_layers * self.num_qubits

    def _build_cnot_chain(self, basis: torch.Tensor) -> torch.Tensor:
        # CNOT(i -> i+1) for i = 0..U-2 applied in order. A permutation ``p``
        # means state_new = state_old[:, p]; composing gates gives p_k = p_{k-1}[f_k].
        permutation = basis.clone()
        for control in range(self.num_qubits - 1):
            control_bit = self._bits[control]
            target_mask = 1 << (self.num_qubits - 2 - control)
            gate_map = torch.where(control_bit == 1, basis ^ target_mask, basis)
            permutation = permutation[gate_map]
        return permutation

    @property
    def metric_circuits_per_step(self) -> int:
        """Hardware metric circuits per client step: one per (layer, rotation family)."""
        return 3 * self.num_layers

    def initial_parameters(
        self, kind: str, scale: float, generator: torch.Generator
    ) -> torch.Tensor:
        """Draw the initial angles.

        Parameters
        ----------
        kind : str
            ``"uniform_2pi"`` for angles in ``[0, 2 pi)`` or ``"normal"`` for
            ``N(0, scale^2)``.
        scale : float
            Standard deviation for ``"normal"``; ignored for ``"uniform_2pi"``.
        generator : torch.Generator
            CPU generator, so the draw is identical across optimizers per seed.

        Returns
        -------
        torch.Tensor
            Angles of shape ``(num_layers, 3, num_qubits)``.

        Raises
        ------
        ValueError
            If ``kind`` is unknown.
        """
        shape = (self.num_layers, 3, self.num_qubits)
        if kind == "uniform_2pi":
            theta = torch.rand(shape, generator=generator, dtype=torch.float64) * (
                2 * math.pi
            )
        elif kind == "normal":
            theta = torch.randn(shape, generator=generator, dtype=torch.float64) * scale
        else:
            raise ValueError(
                f"Unknown model.init '{kind}'; use 'uniform_2pi' or 'normal'"
            )
        return theta.to(device=self.device, dtype=self.real_dtype)

    def encode(self, features: torch.Tensor) -> torch.Tensor:
        """Tensor-product encoding of Eq. 1: ``(cos(pi x / 2), sin(pi x / 2))`` per qubit."""
        state = torch.ones(
            features.shape[0], 1, dtype=self.real_dtype, device=self.device
        )
        angles = features.to(device=self.device, dtype=self.real_dtype) * (math.pi / 2)
        for qubit in range(self.num_qubits):
            pair = torch.stack(
                [torch.cos(angles[:, qubit]), torch.sin(angles[:, qubit])], dim=1
            )
            state = (state[:, :, None] * pair[:, None, :]).reshape(
                features.shape[0], -1
            )
        return state.to(self.complex_dtype)

    def _family_unitary(self, kind: str, angles: torch.Tensor) -> torch.Tensor:
        # kron over qubits; qubit 0 is the leading factor (most significant bit).
        unitary = _single_qubit_gate(kind, angles[0], self.complex_dtype)
        for qubit in range(1, self.num_qubits):
            unitary = torch.kron(
                unitary, _single_qubit_gate(kind, angles[qubit], self.complex_dtype)
            )
        return unitary

    def run_circuit(
        self, theta: torch.Tensor, features: torch.Tensor, record_states: bool = False
    ):
        """Run the circuit on a batch.

        Parameters
        ----------
        theta : torch.Tensor
            Angles of shape ``(num_layers, 3, num_qubits)``.
        features : torch.Tensor
            Inputs of shape ``(B, num_qubits)`` in [0, 1].
        record_states : bool
            Default value is False. If True, also return the detached state
            before each rotation family, in (layer, family) order.

        Returns
        -------
        tuple[torch.Tensor, list[torch.Tensor]]
            Final states ``(B, 2**num_qubits)`` and the recorded states.
        """
        state = self.encode(features)
        recorded: list[torch.Tensor] = []
        for layer in range(self.num_layers):
            state = state[:, self._cnot_chain]
            for family_index, kind in enumerate(_FAMILIES):
                if record_states:
                    recorded.append(state.detach())
                unitary = self._family_unitary(kind, theta[layer, family_index])
                state = state @ unitary.T
        return state, recorded

    def forward(
        self, theta: torch.Tensor, features: torch.Tensor, record_states: bool = False
    ):
        """Logits ``readout_scale * <Z_c>`` for the first ``num_classes`` qubits.

        Parameters
        ----------
        theta : torch.Tensor
            Angles of shape ``(num_layers, 3, num_qubits)``.
        features : torch.Tensor
            Inputs of shape ``(B, num_qubits)`` in [0, 1].
        record_states : bool
            Default value is False. Forwarded to :meth:`run_circuit`.

        Returns
        -------
        tuple[torch.Tensor, list[torch.Tensor]]
            Logits ``(B, num_classes)`` and the recorded states.
        """
        state, recorded = self.run_circuit(theta, features, record_states)
        probabilities = state.real**2 + state.imag**2
        expectation_z = probabilities @ self._z_signs
        return self.readout_scale * expectation_z[:, : self.num_classes], recorded

    def _apply_pauli(self, kind: str, state: torch.Tensor, qubit: int) -> torch.Tensor:
        if kind == "z":
            return state * self._z_signs[:, qubit].to(self.complex_dtype)
        flipped = state[:, self._flip[qubit]]
        if kind == "x":
            return flipped
        # (Y psi)[b] = i (2 bit(b) - 1) psi[b with the qubit's bit flipped]
        return 1j * (2 * self._bits[qubit] - 1).to(self.complex_dtype) * flipped

    def metric_blocks_reference(
        self, states: list[torch.Tensor], metric_scale: float, chunk: int = 2048
    ) -> torch.Tensor:
        """Reference implementation of the block-diagonal metric (slow, per-qubit states).

        Kept to validate :meth:`metric_blocks`; it applies each Pauli operator
        explicitly and forms the Gram matrix of the resulting states.

        Parameters
        ----------
        states : list[torch.Tensor]
            States before each rotation family from ``run_circuit(record_states=True)``.
        metric_scale : float
            Factor on the covariance of the Pauli operators (1/4 for generator P/2).
        chunk : int
            Default value is 2048. Batch chunk size bounding memory.

        Returns
        -------
        torch.Tensor
            Blocks of shape ``(num_layers, 3, num_qubits, num_qubits)``.
        """
        blocks = torch.zeros(
            self.num_layers,
            3,
            self.num_qubits,
            self.num_qubits,
            dtype=self.real_dtype,
            device=self.device,
        )
        for index, state in enumerate(states):
            layer, family_index = divmod(index, 3)
            kind = _FAMILIES[family_index]
            total = torch.zeros(
                self.num_qubits,
                self.num_qubits,
                dtype=self.real_dtype,
                device=self.device,
            )
            for start in range(0, state.shape[0], chunk):
                part = state[start : start + chunk]
                images = torch.stack(
                    [
                        self._apply_pauli(kind, part, qubit)
                        for qubit in range(self.num_qubits)
                    ],
                    dim=1,
                )  # (b, U, D)
                gram = torch.einsum("bid,bjd->bij", images.conj(), images).real
                mean = torch.einsum("bd,bid->bi", part.conj(), images).real
                covariance = gram - mean[:, :, None] * mean[:, None, :]
                total += covariance.sum(dim=0)
            blocks[layer, family_index] = metric_scale * total / state.shape[0]
        return blocks

    def _z_basis_rotation(self, kind: str) -> torch.Tensor | None:
        """Unitary ``W`` with ``<psi|P_i P_j|psi> = <W psi|Z_i Z_j|W psi>`` for P in X, Y.

        ``X = H Z H`` and ``Y = S X S^dagger`` give ``W = (H)^(x)U`` for X and
        ``W = (H S^dagger)^(x)U`` for Y. Z needs no rotation.
        """
        if kind == "z":
            return None
        hadamard = torch.tensor(
            [[1, 1], [1, -1]], dtype=self.complex_dtype
        ) / math.sqrt(2)
        single = hadamard
        if kind == "y":
            single = hadamard @ torch.diag(
                torch.tensor([1, -1j], dtype=self.complex_dtype)
            )
        rotation = single
        for _ in range(1, self.num_qubits):
            rotation = torch.kron(rotation, single)
        return rotation.to(self.device)

    def metric_blocks(
        self, states: list[torch.Tensor], metric_scale: float
    ) -> torch.Tensor:
        """Block-diagonal Fubini-Study metric of Eqs. 6-10, averaged over the batch.

        Every Pauli correlation of a rotation family becomes a Z correlation of
        the state rotated into that family's eigenbasis, so one matrix product
        and two small contractions replace the per-qubit state stack of
        :meth:`metric_blocks_reference` (which it equals to machine precision).

        Parameters
        ----------
        states : list[torch.Tensor]
            States before each rotation family from ``run_circuit(record_states=True)``.
        metric_scale : float
            Factor on the covariance of the Pauli operators (1/4 for generator P/2).

        Returns
        -------
        torch.Tensor
            Blocks of shape ``(num_layers, 3, num_qubits, num_qubits)``.
        """
        if not hasattr(self, "_rotations"):
            self._rotations = {kind: self._z_basis_rotation(kind) for kind in _FAMILIES}
            signs = self._z_signs
            self._sign_pairs = (signs[:, :, None] * signs[:, None, :]).reshape(
                self.dim, -1
            )
        blocks = torch.zeros(
            self.num_layers,
            3,
            self.num_qubits,
            self.num_qubits,
            dtype=self.real_dtype,
            device=self.device,
        )
        for index, state in enumerate(states):
            layer, family_index = divmod(index, 3)
            rotation = self._rotations[_FAMILIES[family_index]]
            rotated = state if rotation is None else state @ rotation.T
            probabilities = rotated.real**2 + rotated.imag**2  # (B, D)
            mean_z = probabilities @ self._z_signs  # (B, U): <P_i> per sample
            second_moment = (probabilities.mean(dim=0) @ self._sign_pairs).reshape(
                self.num_qubits, self.num_qubits
            )  # batch mean of <P_i P_j>
            mean_outer = mean_z.T @ mean_z / state.shape[0]  # batch mean of <P_i><P_j>
            blocks[layer, family_index] = metric_scale * (second_moment - mean_outer)
        return blocks

    def natural_gradient(
        self, gradient: torch.Tensor, blocks: torch.Tensor, damping: float
    ) -> torch.Tensor:
        """Apply the damped inverse of each metric block to the matching gradient block.

        Parameters
        ----------
        gradient : torch.Tensor
            Euclidean gradient of shape ``(num_layers, 3, num_qubits)``.
        blocks : torch.Tensor
            Metric blocks from :meth:`metric_blocks`.
        damping : float
            Tikhonov term added to every block before solving.

        Returns
        -------
        torch.Tensor
            ``(g + damping I)^-1 grad`` per block, same shape as ``gradient``.
        """
        eye = torch.eye(self.num_qubits, dtype=blocks.dtype, device=blocks.device)
        solved = torch.linalg.solve(blocks + damping * eye, gradient.unsqueeze(-1))
        return solved.squeeze(-1)
