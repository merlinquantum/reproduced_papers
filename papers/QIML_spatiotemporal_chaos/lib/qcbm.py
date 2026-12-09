"""Exact statevector quantum circuit Born machine (QCBM) for the Q-Prior.

Circuit layout follows the authors' released generator
(``script/QPRIOR_ks_final.py``; LOG.md D3), not the paper's text:

* ``n_layers`` layers; each applies, on every qubit ``i``,
  ``RY(θ[l,0,i])`` then ``RZ(θ[l,1,i])`` then ``RX(θ[l,2,i])``, followed by a
  CNOT chain ``CNOT(0,1), CNOT(1,2), …, CNOT(n-2,n-1)``;
* parameters are stored flat with index ``l*3n + k*n + i`` for rotation
  ``k ∈ {RY, RZ, RX}`` (same order as the released code);
* the output is the exact Born distribution ``p(x) = |<x|U(θ)|0…0>|²``
  (PennyLane ``qml.probs`` with ``default.qubit``), no shot noise.

Basis ordering: qubit 0 is the most significant bit of the bitstring index
(PennyLane's wire order), so ``p`` is indexed like ``qml.probs``.

The released training loss is ``Σ_x (p(x) − h(x))²`` against an empirical
histogram ``h`` (called "MMD" in the code but kernel-free; LOG.md D2).
"""

from __future__ import annotations

import logging
import math

import torch

logger = logging.getLogger(__name__)

_COMPLEX = torch.complex128
_REAL = torch.float64


def _single_qubit_gate(
    state: torch.Tensor, gate: torch.Tensor, wire: int
) -> torch.Tensor:
    """Apply a 2×2 gate to ``wire`` of a ``(2,)*n`` state tensor."""
    state = torch.movedim(state, wire, 0)
    state = torch.tensordot(gate, state, dims=([1], [0]))
    return torch.movedim(state, 0, wire)


def _cnot(state: torch.Tensor, control: int, target: int) -> torch.Tensor:
    """Apply CNOT by flipping the target axis on the control=1 slice."""
    state = torch.movedim(state, (control, target), (0, 1))
    flipped = torch.stack((state[0], state[1].flip(0)), dim=0)
    return torch.movedim(flipped, (0, 1), (control, target))


def _rotation(axis: str, theta: torch.Tensor) -> torch.Tensor:
    """Return the 2×2 rotation matrix ``exp(-i θ σ/2)`` for σ ∈ {X, Y, Z}."""
    c = torch.cos(theta / 2).to(_COMPLEX)
    s = torch.sin(theta / 2).to(_COMPLEX)
    zero = torch.zeros((), dtype=_COMPLEX)
    if axis == "y":
        return torch.stack((torch.stack((c, -s)), torch.stack((s, c))))
    if axis == "x":
        return torch.stack((torch.stack((c, -1j * s)), torch.stack((-1j * s, c))))
    if axis == "z":
        phase = torch.exp(-0.5j * theta.to(_COMPLEX))
        return torch.stack(
            (torch.stack((phase, zero)), torch.stack((zero, phase.conj())))
        )
    raise ValueError(axis)


def born_probabilities(
    params: torch.Tensor, n_qubits: int, n_layers: int
) -> torch.Tensor:
    """Exact Born distribution of the RY·RZ·RX + CNOT-chain circuit.

    Parameters
    ----------
    params : torch.Tensor
        Flat angles of length ``3 * n_qubits * n_layers``.
    n_qubits : int
        Number of qubits; the output has ``2**n_qubits`` entries.
    n_layers : int
        Number of circuit layers.

    Returns
    -------
    torch.Tensor
        Float64 probabilities, shape ``(2**n_qubits,)``, summing to 1.
    """
    expected = 3 * n_qubits * n_layers
    if params.numel() != expected:
        raise ValueError(f"Expected {expected} parameters, got {params.numel()}")
    state = torch.zeros((2,) * n_qubits, dtype=_COMPLEX)
    state[(0,) * n_qubits] = 1.0
    for layer in range(n_layers):
        base = layer * 3 * n_qubits
        for wire in range(n_qubits):
            state = _single_qubit_gate(state, _rotation("y", params[base + wire]), wire)
            state = _single_qubit_gate(
                state, _rotation("z", params[base + n_qubits + wire]), wire
            )
            state = _single_qubit_gate(
                state, _rotation("x", params[base + 2 * n_qubits + wire]), wire
            )
        for wire in range(n_qubits - 1):
            state = _cnot(state, wire, wire + 1)
    return (state.abs() ** 2).reshape(-1).to(_REAL)


class QCBM(torch.nn.Module):
    """Trainable QCBM with the authors' initialisation ``θ ~ N(0, 1)``.

    Parameters
    ----------
    n_qubits : int
        Number of qubits.
    n_layers : int
        Number of layers.
    generator : torch.Generator
        Seeded generator for the initial angles.
    """

    def __init__(self, n_qubits: int, n_layers: int, generator: torch.Generator):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        # The released code uses torch.randn (N(0,1)); the paper states U[-π, π] (LOG.md D4).
        self.params = torch.nn.Parameter(
            torch.randn(3 * n_qubits * n_layers, generator=generator, dtype=_REAL)
        )

    def forward(self) -> torch.Tensor:
        return born_probabilities(self.params, self.n_qubits, self.n_layers)

    @property
    def n_params(self) -> int:
        return self.params.numel()


def sample_histogram(
    probs: torch.Tensor, shots: int, generator: torch.Generator
) -> torch.Tensor:
    """Finite-shot estimate of a Born distribution (used for the C6 shot study).

    Parameters
    ----------
    probs : torch.Tensor
        Exact probabilities.
    shots : int
        Number of measurement shots.
    generator : torch.Generator
        Seeded sampler.

    Returns
    -------
    torch.Tensor
        Normalised empirical frequencies, same shape as ``probs``.
    """
    samples = torch.multinomial(
        probs.detach().float(), shots, replacement=True, generator=generator
    )
    counts = torch.bincount(samples, minlength=probs.numel()).to(_REAL)
    return counts / shots


def fit_qcbm_to_histogram(
    target: torch.Tensor,
    n_qubits: int,
    n_layers: int,
    epochs: int,
    lr: float,
    seed: int,
    log_every: int,
    label: str,
) -> tuple[QCBM, list[float]]:
    """Fit a QCBM to a histogram with the released squared-L2 loss and Adam.

    Parameters
    ----------
    target : torch.Tensor
        Normalised histogram of length ``2**n_qubits``.
    n_qubits, n_layers : int
        Circuit size.
    epochs : int
        Adam steps (one exact-probability evaluation per step).
    lr : float
        Adam learning rate (released: 0.002, betas (0.9, 0.99)).
    seed : int
        Seed for the initial angles.
    log_every : int
        Log ``PRIOR_FIT_ITERATION`` at INFO every this many steps.
    label : str
        Identifier for log lines (e.g. ``global`` or ``traj=17``).

    Returns
    -------
    tuple
        Trained model and the loss history.
    """
    if target.numel() != 2**n_qubits:
        raise ValueError(f"Histogram has {target.numel()} bins, expected {2**n_qubits}")
    target = target.to(_REAL)
    model = QCBM(n_qubits, n_layers, torch.Generator().manual_seed(seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.99))
    history: list[float] = []
    for step in range(1, epochs + 1):
        optimizer.zero_grad()
        loss = torch.sum((model() - target) ** 2)
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
        if step % log_every == 0 or step == epochs:
            logger.info(
                "PRIOR_FIT_ITERATION | unit=%s | step=%d/%d | loss_l2sq=%.6e",
                label,
                step,
                epochs,
                history[-1],
            )
    return model, history


def expected_parameter_count(n_qubits: int, n_layers: int) -> int:
    """Number of rotation angles in the released circuit (3 per qubit per layer)."""
    return 3 * n_qubits * n_layers


def n_bins_for(n_qubits: int) -> int:
    """Histogram resolution addressed by the register (``2**n_qubits``)."""
    return int(math.pow(2, n_qubits))
