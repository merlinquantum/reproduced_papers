"""KQRC-RM: kernelized quantum reservoir computing with repeated measurement (Sec. II B).

Circuit per timestep (Fig. 1, Eqs. 1-8), S streams with n system qubits q_{s,i} and
n ancillas a_{s,i} each:

1. encoding U_enc^(s)(x_t^(s)) on stream s: RX(phi + a x), RZ(phi + a x) on every
   qubit, a brickwork CNOT block (pairs (0,1),(2,3),... then (1,2),(3,4),...),
   RY(phi + a x) on every qubit (Fig. 1 inset); a = ``angle_scale``;
2. optional extra intra-stream unitary (``intra="cnot_chain"``: CNOT(i, i+1) ladder);
3. inter-stream coupling CNOT(q_{s,n-1} -> q_{s+1,0}) for s = 1..S-1 (Eq. 3);
4. system -> ancilla CNOT on every qubit (U_SA, Fig. 1), ancillas measured in Z and
   reset; the system keeps the ensemble-averaged post-measurement state (Eqs. 5-8).

**Structural fact used for simulation (tested in tests/test_kqrc.py).** A CNOT from a
system qubit onto a fresh ancilla, followed by a Z measurement of the ancilla and an
average over outcomes, is exactly a Z-dephasing of the system qubit; the ancilla
outcome equals the system bit. Every system qubit is measured this way at every step,
so the carried state rho_t is diagonal: the reservoir memory is a probability
distribution over system bitstrings, and one timestep is the stochastic map
p'(b') = sum_b |<b'|U(x)|b>|^2 p(b). A CNOT applied right before (Eq. 3 ordering) or
right after (Fig. 1 ordering) the Z measurement acts on the bits as a classical XOR.
Streams therefore evolve as independent n-qubit circuits applied to basis states, and
the inter-stream coupling is the XOR of stream s's tail bit into stream s+1's head bit.

Simulation:
* ``TrajectoryReservoir``: each shot is a trajectory of sampled bitstrings (the
  paper's shot-based estimate of p_t); exact per-stream statevectors, batched over
  shots and streams on ``device``.
* ``exact_marginals``: exact propagation of the joint distribution (small sizes only),
  the reference for tests and for an exact-probability control.

Features (Eq. 9-10): per-stream ancilla marginals. The paper tracks N_b basis-state
probabilities without saying which; declared choice (LOG.md): the n single-ancilla
probabilities P(m_{s,i} = 1) per stream.
"""

from __future__ import annotations

import itertools
import logging
import math

import numpy as np
import torch

logger = logging.getLogger(__name__)

COUPLING_ORDERS = ("before_measure", "after_measure")
INTRA_OPTIONS = ("none", "cnot_chain")


def _cnot_permutation(n: int, pairs) -> np.ndarray:
    """Basis-index permutation of a sequence of CNOT(control, target) gates.

    Qubit 0 is the most significant bit. Returns ``perm`` with
    ``U|i> = |perm[i]>``.
    """
    index = np.arange(2**n)
    for control, target in pairs:
        cbit = (index >> (n - 1 - control)) & 1
        index = index ^ (cbit << (n - 1 - target))
    return index


def brickwork_pairs(n: int) -> list[tuple[int, int]]:
    """CNOT pairs of the encoding brickwork: even bonds, then odd bonds."""
    return [(i, i + 1) for i in range(0, n - 1, 2)] + [
        (i, i + 1) for i in range(1, n - 1, 2)
    ]


class StreamUnitary:
    """The per-stream unitary U(x) = [U_intra] . U_enc(x) acting on basis states.

    Parameters
    ----------
    n_qubits : int
        System qubits per stream.
    phi : float
        Rotation offset phi (Fig. 1 inset).
    angle_scale : float
        Multiplier of the scaled input x in every rotation angle.
    intra : str
        ``"none"`` or ``"cnot_chain"``.
    device, dtype : torch device and complex dtype.
    """

    def __init__(
        self, n_qubits, phi, angle_scale, intra, device, dtype=torch.complex128
    ):
        if intra not in INTRA_OPTIONS:
            raise ValueError(f"intra must be one of {INTRA_OPTIONS}, got {intra!r}")
        self.n = n_qubits
        self.phi = float(phi)
        self.angle_scale = float(angle_scale)
        self.device = torch.device(device)
        self.dtype = dtype
        perm = _cnot_permutation(n_qubits, brickwork_pairs(n_qubits))
        # new_state[perm[i]] = state[i]  <=>  new_state = state[:, inverse]
        self.brickwork_inverse = torch.as_tensor(np.argsort(perm), device=self.device)
        self.chain_inverse = None
        if intra == "cnot_chain":
            chain = _cnot_permutation(
                n_qubits, [(i, i + 1) for i in range(n_qubits - 1)]
            )
            self.chain_inverse = torch.as_tensor(np.argsort(chain), device=self.device)

    def angle(self, x: torch.Tensor) -> torch.Tensor:
        return self.phi + self.angle_scale * x

    def apply_to_basis(self, bits: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """U(x)|b> for a batch of basis states.

        Parameters
        ----------
        bits : torch.Tensor
            Integer bits, shape ``(B, n)``.
        x : torch.Tensor
            Scaled input per batch row, shape ``(B,)``.

        Returns
        -------
        torch.Tensor
            Statevectors, shape ``(B, 2^n)``.
        """
        theta = self.angle(x).to(torch.float64)
        c, s = torch.cos(theta / 2), torch.sin(theta / 2)
        # RX(t)|0> = (c, -i s), RX(t)|1> = (-i s, c); then RZ(t) = diag(e^{-it/2}, e^{it/2})
        zero = torch.stack([c.to(self.dtype), (-1j * s).to(self.dtype)], dim=-1)
        one = torch.stack([(-1j * s).to(self.dtype), c.to(self.dtype)], dim=-1)
        rz = torch.stack(
            [torch.exp(-0.5j * theta), torch.exp(0.5j * theta)], dim=-1
        ).to(self.dtype)
        single = (
            torch.where(bits[..., None].bool(), one[:, None, :], zero[:, None, :])
            * rz[:, None, :]
        )
        state = single[:, 0, :]
        for q in range(1, self.n):
            state = (state[:, :, None] * single[:, q, None, :]).reshape(
                state.shape[0], -1
            )
        state = state[:, self.brickwork_inverse]
        ry = torch.stack(
            [torch.stack([c, -s], -1), torch.stack([s, c], -1)], dim=-2
        ).to(self.dtype)  # (B, 2, 2) RY(t) = [[c, -s], [s, c]]
        B = state.shape[0]
        for q in range(self.n):
            view = state.reshape(B, 2**q, 2, 2 ** (self.n - q - 1))
            state = torch.einsum("bij,bajc->baic", ry, view).reshape(B, -1)
        if self.chain_inverse is not None:
            state = state[:, self.chain_inverse]
        return state

    def transition_matrix(self, x: float) -> np.ndarray:
        """T[b', b] = |<b'|U(x)|b>|^2 for one scalar input (small n only)."""
        n = self.n
        bits = torch.as_tensor(
            [[(i >> (n - 1 - q)) & 1 for q in range(n)] for i in range(2**n)],
            device=self.device,
        )
        states = self.apply_to_basis(
            bits, torch.full((2**n,), float(x), device=self.device)
        )
        return (states.abs() ** 2).T.cpu().numpy()


def _xor_coupling(bits: torch.Tensor) -> torch.Tensor:
    """CNOT(q_{s,n-1} -> q_{s+1,0}) for s = 0..S-2 on measured bits, shape (B, S, n)."""
    out = bits.clone()
    for s in range(bits.shape[1] - 1):
        out[:, s + 1, 0] ^= out[:, s, -1]
    return out


class TrajectoryReservoir:
    """Shot-based KQRC-RM reservoir (the paper's repeated-measurement estimator).

    Parameters
    ----------
    n_streams, n_qubits : int
        S and n.
    phi, angle_scale : float
        Encoding offset and input scale.
    coupling : str
        ``"chain"`` (inter-stream CNOTs) or ``"none"`` (independent streams).
    coupling_order : str
        ``"before_measure"`` (Eq. 3-5 order: outcomes include the XOR) or
        ``"after_measure"`` (Fig. 1 order: outcomes before the XOR, carried state after).
    intra : str
        See ``StreamUnitary``.
    shots : int
        Trajectories (repeated circuit executions).
    generator : torch.Generator
        Seeded sampler.
    device : str
        Torch device.
    chunk : int
        Shots processed at once (memory bound: chunk x S x 2^n complex amplitudes).
    """

    def __init__(
        self,
        n_streams,
        n_qubits,
        phi,
        angle_scale,
        coupling,
        coupling_order,
        intra,
        shots,
        generator,
        device,
        chunk=1024,
    ):
        if coupling not in ("chain", "none"):
            raise ValueError(f"coupling must be 'chain' or 'none', got {coupling!r}")
        if coupling_order not in COUPLING_ORDERS:
            raise ValueError(f"coupling_order must be one of {COUPLING_ORDERS}")
        self.S, self.n = n_streams, n_qubits
        self.coupling = coupling
        self.coupling_order = coupling_order
        self.shots = shots
        self.generator = generator
        self.device = torch.device(device)
        self.chunk = chunk
        self.unitary = StreamUnitary(n_qubits, phi, angle_scale, intra, device)

    def _step(self, bits: torch.Tensor, x: torch.Tensor):
        """One timestep for a chunk: returns (ancilla outcomes, carried bits)."""
        B = bits.shape[0]
        flat_bits = bits.reshape(B * self.S, self.n)
        flat_x = x.repeat(B)  # x has shape (S,), rows ordered (shot, stream)
        states = self.unitary.apply_to_basis(flat_bits, flat_x)
        probs = (states.abs() ** 2).real.to(torch.float64)
        index = torch.multinomial(probs, 1, generator=self.generator).squeeze(1)
        shifts = torch.arange(self.n - 1, -1, -1, device=self.device)
        sampled = ((index[:, None] >> shifts) & 1).reshape(B, self.S, self.n)
        if self.coupling == "none":
            return sampled, sampled
        coupled = _xor_coupling(sampled)
        if self.coupling_order == "before_measure":
            return coupled, coupled
        return sampled, coupled

    def run(self, inputs: np.ndarray) -> np.ndarray:
        """Drive the reservoir from |0...0> with scaled inputs.

        Parameters
        ----------
        inputs : numpy.ndarray
            Scaled inputs x_t^(s), shape ``(T, S)``.

        Returns
        -------
        numpy.ndarray
            Ancilla marginals P(m_{s,i} = 1), shape ``(T, S, n)`` (shot estimates).
        """
        T = inputs.shape[0]
        x_all = torch.as_tensor(inputs, dtype=torch.float64, device=self.device)
        totals = torch.zeros(T, self.S, self.n, dtype=torch.float64, device=self.device)
        for start in range(0, self.shots, self.chunk):
            size = min(self.chunk, self.shots - start)
            bits = torch.zeros(
                size, self.S, self.n, dtype=torch.long, device=self.device
            )
            for t in range(T):
                outcomes, bits = self._step(bits, x_all[t])
                totals[t] += outcomes.sum(0).to(torch.float64)
        return (totals / self.shots).cpu().numpy()


def exact_marginals(
    inputs: np.ndarray,
    n_qubits: int,
    phi: float,
    angle_scale: float,
    coupling: str,
    coupling_order: str,
    intra: str = "none",
) -> np.ndarray:
    """Exact ancilla marginals by propagating the joint bitstring distribution.

    Only for ``S * n <= 14``. Same conventions and output shape as
    ``TrajectoryReservoir.run``; the infinite-shot limit of the trajectory estimator.
    """
    T, S = inputs.shape
    n = n_qubits
    if S * n > 14:
        raise ValueError("exact_marginals is limited to S * n <= 14")
    unitary = StreamUnitary(n, phi, angle_scale, intra, "cpu")
    N = 2 ** (S * n)
    joint_bits = np.array(list(itertools.product((0, 1), repeat=S * n)), dtype=np.int64)
    weights = 2 ** np.arange(S * n - 1, -1, -1)
    xor_index = np.arange(N)
    if coupling == "chain":
        coupled_bits = _xor_coupling(
            torch.as_tensor(joint_bits.reshape(N, S, n))
        ).numpy()
        xor_index = coupled_bits.reshape(N, S * n) @ weights
    p = np.zeros(N)
    p[0] = 1.0
    out = np.zeros((T, S, n))
    for t in range(T):
        T_joint = np.ones((1, 1))
        for s in range(S):
            T_joint = np.kron(T_joint, unitary.transition_matrix(float(inputs[t, s])))
        sampled = T_joint @ p
        coupled = np.zeros(N)
        np.add.at(coupled, xor_index, sampled)
        measured = (
            coupled
            if (coupling == "chain" and coupling_order == "before_measure")
            else sampled
        )
        out[t] = (measured @ joint_bits).reshape(S, n)
        p = coupled if coupling == "chain" else sampled
    return out


def density_matrix_reference(
    inputs: np.ndarray, n_qubits: int, phi: float, angle_scale: float, coupling: str
) -> np.ndarray:
    """Literal Eqs. 1-8 with explicit ancillas (tiny sizes; test reference only).

    Builds the full system+ancilla density matrix, applies U_enc, the inter-stream
    CNOTs (Eq. 3 order), the system->ancilla CNOTs, measures the ancillas, averages
    the post-measurement system states (Eq. 8) and resets the ancillas. Returns the
    ancilla marginals P(m_{s,i} = 1), shape ``(T, S, n)``.
    """
    T, S = inputs.shape
    n = n_qubits
    n_sys = S * n
    total = 2 * n_sys  # system qubits first (stream-major), then ancillas
    unitary = StreamUnitary(n, phi, angle_scale, "none", "cpu")

    def cnot(control, target):
        perm = _cnot_permutation(total, [(control, target)])
        U = np.zeros((2**total, 2**total))
        U[perm, np.arange(2**total)] = 1.0
        return U

    def stream_unitary_full(x_vector):
        U = np.ones((1, 1), dtype=complex)
        for s in range(S):
            n_bits = torch.as_tensor(
                [[(i >> (n - 1 - q)) & 1 for q in range(n)] for i in range(2**n)]
            )
            cols = unitary.apply_to_basis(
                n_bits, torch.full((2**n,), float(x_vector[s]))
            ).T.numpy()  # cols[:, b] = U|b>
            U = np.kron(U, cols)
        return np.kron(U, np.eye(2**n_sys))

    rho_sys = np.zeros((2**n_sys, 2**n_sys), dtype=complex)
    rho_sys[0, 0] = 1.0
    zero_anc = np.zeros((2**n_sys, 2**n_sys))
    zero_anc[0, 0] = 1.0
    inter = np.eye(2**total)
    if coupling == "chain":
        for s in range(S - 1):
            inter = cnot(s * n + n - 1, (s + 1) * n) @ inter
    sa = np.eye(2**total)
    for q in range(n_sys):
        sa = cnot(q, n_sys + q) @ sa
    out = np.zeros((T, S, n))
    for t in range(T):
        rho = np.kron(rho_sys, zero_anc)
        U = sa @ inter @ stream_unitary_full(inputs[t])
        rho = U @ rho @ U.conj().T
        new_sys = np.zeros_like(rho_sys)
        probs = np.zeros(2**n_sys)
        rho4 = rho.reshape(2**n_sys, 2**n_sys, 2**n_sys, 2**n_sys)
        for m in range(2**n_sys):
            block = rho4[:, m, :, m]  # project ancillas on |m>, trace them out
            probs[m] = np.real(np.trace(block))
            new_sys += block  # sum_m p(m) rho^(m) = sum_m projected block
        rho_sys = new_sys
        anc_bits = np.array(list(itertools.product((0, 1), repeat=n_sys)))
        out[t] = (probs @ anc_bits).reshape(S, n)
    return out


def reservoir_features(marginals: np.ndarray, streams=None) -> np.ndarray:
    """Flatten per-stream marginals (T, S, n) into per-hour features (T, len(streams) * n)."""
    selected = marginals if streams is None else marginals[:, list(streams), :]
    return selected.reshape(marginals.shape[0], -1)


def log_shot_noise(shots: int) -> float:
    """Worst-case standard error of a marginal estimate, 1 / (2 sqrt(shots))."""
    return 0.5 / math.sqrt(shots)
