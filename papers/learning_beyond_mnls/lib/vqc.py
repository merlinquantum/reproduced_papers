"""Trainable variational quantum circuit for the E11 extension (statevector, torch).

Model (the paper's simple quantum Fourier model, Eq. 17, with a trainable V):

    f_theta(x) = <psi(x)| W(theta)^dag O W(theta) |psi(x)>,  psi(x) = S(x) |+>^n,

where S(x) = exp(-i x H) is the encoding of ``lib/quantum.py`` and W(theta) is a
hardware-efficient ansatz: ``depth`` layers of [RY(theta) RZ(theta) on every
qubit, then a CNOT ladder 0->1->...->n-1]. The model is linear in the Fourier
features of the encoding's spectrum, and its weight vector beta_Q(theta) is
read off exactly with ``quantum.fourier_coefficients``.

Gradients: autograd through the exact statevector simulation (LOG.md, gradient
method). The paper trains nothing, so there is no paper gradient method to match.
"""

from __future__ import annotations

import logging
import math

import numpy as np
import torch

from . import quantum

logger = logging.getLogger(__name__)


def _cnot_ladder_permutation(n: int) -> np.ndarray:
    """Index permutation of the CNOT ladder CNOT(0,1) CNOT(1,2) ... CNOT(n-2,n-1).

    Qubit 0 is the most significant bit (``lib/quantum.py`` convention).
    Returns ``perm`` with (U psi)[perm[i]] = psi[i].
    """
    N = 2**n
    perm = np.arange(N)
    for control in range(n - 1):
        target = control + 1
        control_bit = n - 1 - control
        target_bit = n - 1 - target
        flipped = perm ^ (((perm >> control_bit) & 1) << target_bit)
        perm = flipped
    return perm


class HardwareEfficientVQC(torch.nn.Module):
    """Simple quantum Fourier model with a trainable hardware-efficient V.

    Parameters
    ----------
    n_qubits : int
        Number of qubits.
    depth : int
        Number of trainable layers.
    encoding : str
        ``"ternary"`` or ``"pauli"`` (see ``lib/quantum.py``).
    observable_name : str
        Observable, e.g. ``"Z0"``.
    init : str
        ``"small"`` (theta ~ N(0, init_scale^2), near the identity) or
        ``"uniform"`` (theta ~ U[0, 2 pi)).
    init_scale : float
        Standard deviation for ``"small"``.
    generator : torch.Generator
        Seeded generator for the initial parameters.
    device : torch.device | str
        Device for parameters and buffers.
    """

    def __init__(
        self,
        n_qubits,
        depth,
        encoding,
        observable_name,
        init,
        init_scale,
        generator,
        device,
    ):
        super().__init__()
        self.n_qubits = n_qubits
        self.depth = depth
        self.encoding = encoding
        N = 2**n_qubits
        shape = (depth, n_qubits, 2)
        if init == "small":
            theta = (
                torch.randn(shape, generator=generator, dtype=torch.float64)
                * init_scale
            )
        elif init == "uniform":
            theta = (
                torch.rand(shape, generator=generator, dtype=torch.float64)
                * 2
                * math.pi
            )
        else:
            raise ValueError(f"Unknown init {init!r}")
        self.theta = torch.nn.Parameter(theta.to(device))
        eigenvalues = quantum.encoding_eigenvalues(encoding, n_qubits)
        self.register_buffer(
            "eigenvalues",
            torch.as_tensor(eigenvalues, dtype=torch.float64, device=device),
        )
        self.register_buffer(
            "observable",
            torch.as_tensor(
                quantum.observable(n_qubits, observable_name), device=device
            ),
        )
        ladder = _cnot_ladder_permutation(n_qubits)
        # Row r of (ladder @ W) is row inverse_ladder[r] of W.
        self.register_buffer(
            "inverse_ladder", torch.as_tensor(np.argsort(ladder), device=device)
        )
        self.register_buffer(
            "plus_state",
            torch.full((N,), 1.0 / math.sqrt(N), dtype=torch.complex128, device=device),
        )

    @staticmethod
    def _ry_rz(theta_y: torch.Tensor, theta_z: torch.Tensor) -> torch.Tensor:
        """2x2 matrix RZ(theta_z) RY(theta_y) (RY applied first)."""
        c = torch.cos(theta_y / 2).to(torch.complex128)
        s = torch.sin(theta_y / 2).to(torch.complex128)
        ry = torch.stack([torch.stack([c, -s]), torch.stack([s, c])])
        phase = torch.exp(-0.5j * theta_z.to(torch.complex128))
        rz = torch.diag(torch.stack([phase, phase.conj()]))
        return rz @ ry

    def unitary(self) -> torch.Tensor:
        """Full 2^n x 2^n matrix W(theta)."""
        N = 2**self.n_qubits
        W = torch.eye(N, dtype=torch.complex128, device=self.theta.device)
        for layer in range(self.depth):
            single = None
            for qubit in range(self.n_qubits):
                gate = self._ry_rz(
                    self.theta[layer, qubit, 0], self.theta[layer, qubit, 1]
                )
                single = gate if single is None else torch.kron(single, gate)
            W = single @ W
            W = W[self.inverse_ladder]
        return W

    def effective_observable(self) -> torch.Tensor:
        """A(theta) = W^dag O W."""
        W = self.unitary()
        return W.conj().T @ self.observable @ W

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """f_theta(x) for scalar inputs x of shape ``(B,)`` or ``(B, 1)``."""
        x = x.reshape(-1).to(torch.float64)
        states = (
            torch.exp(-1j * torch.outer(x, self.eigenvalues)) * self.plus_state[None, :]
        )
        A = self.effective_observable()
        return torch.real(torch.einsum("bi,ij,bj->b", states.conj(), A, states))

    def fourier_coefficients(self) -> tuple[np.ndarray, np.ndarray]:
        """Exact Fourier coefficients of the current model (detached, numpy)."""
        A = self.effective_observable().detach().cpu().numpy()
        eigenvalues = self.eigenvalues.cpu().numpy()
        return quantum.fourier_coefficients(
            A, quantum.plus_state_density(A.shape[0]), eigenvalues
        )

    def n_parameters(self) -> int:
        """Number of trainable angles."""
        return int(self.theta.numel())


def train_vqc(
    model, X, y, optimizer_name, lr, max_steps, target_mse, checkpoint_every, label
):
    """Full-batch MSE training of a VQC until interpolation or the step cap.

    Parameters
    ----------
    model : HardwareEfficientVQC
        Model to train in place.
    X, y : torch.Tensor
        Training inputs ``(M,)`` and labels ``(M,)`` on the model's device.
    optimizer_name : str
        ``"adam"`` or ``"gd"`` (plain SGD on the full batch).
    lr : float
        Learning rate.
    max_steps : int
        Iteration cap.
    target_mse : float
        Stop when the training MSE is at or below this (interpolation threshold).
    checkpoint_every : int
        Log a TRAIN_STEP_COMPLETED line every this many steps.
    label : str
        Prefix for log lines.

    Returns
    -------
    dict
        ``steps``, ``train_mse``, ``interpolated`` and ``history``.
    """
    if optimizer_name == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    elif optimizer_name == "gd":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    else:
        raise ValueError(f"Unknown optimizer {optimizer_name!r}")
    history = []
    mse_value = float("nan")
    step = 0
    for step in range(1, max_steps + 1):
        optimizer.zero_grad()
        loss = torch.mean((model(X) - y) ** 2)
        loss.backward()
        optimizer.step()
        mse_value = float(loss.detach())
        done = mse_value <= target_mse
        if step % checkpoint_every == 0 or done or step == max_steps:
            history.append({"step": step, "train_mse": mse_value})
            logger.info(
                "TRAIN_STEP_COMPLETED | %s | optimizer=%s | step=%d/%d | train_mse=%.3e",
                label,
                optimizer_name,
                step,
                max_steps,
                mse_value,
            )
        if done:
            break
    with torch.no_grad():
        final_mse = float(torch.mean((model(X) - y) ** 2))
    return {
        "steps": step,
        "train_mse": final_mse,
        "interpolated": final_mse <= target_mse,
        "history": history,
    }
