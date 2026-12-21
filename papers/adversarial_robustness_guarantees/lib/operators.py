"""Dense-operator tools: Heisenberg evolution, local-operator entanglement, OTOC.

Operators are dense tensors of shape ``(E, d, d)`` with ``d = 2**n`` and the
qubit-ordering convention of :mod:`lib.statevector`.

Universal-attack convention
---------------------------
The prediction is ``y(x) = <psi| U^dag Z_0 U |psi>`` (Eq. 5). The attack ``W``
with ``W^dag (U^dag Z_0 U) W = -U^dag Z_0 U`` (Eq. 16) is ``W_univ = U^dag F U``
with the flip operator ``F = X_0`` (Eq. 99): the "backwards circuit-evolved
flip operator" of Thm. 3. Its local-operator entanglement is what Thm. 3 bounds.
"""

from __future__ import annotations

import math

import torch

from .circuits import Circuit, GateOp, apply_circuit
from .statevector import CNOT, PAULI_X, PAULI_Z


def single_site_operator(
    local: torch.Tensor, qubit: int, n_qubits: int
) -> torch.Tensor:
    """Dense ``I (x) ... (x) local (x) ... (x) I`` on ``qubit``.

    Parameters
    ----------
    local : torch.Tensor
        ``(2, 2)`` or ``(E, 2, 2)`` matrix.
    qubit : int
        Target qubit.
    n_qubits : int
        Number of qubits.

    Returns
    -------
    torch.Tensor
        ``(E, d, d)`` (``E = 1`` for an unbatched ``local``).
    """
    if local.dim() == 2:
        local = local[None]
    # QR-based Haar samples are column-major; torch.kron needs contiguous blocks.
    local = local.contiguous()
    left = torch.eye(2**qubit, dtype=local.dtype, device=local.device)
    right = torch.eye(
        2 ** (n_qubits - qubit - 1), dtype=local.dtype, device=local.device
    )
    return torch.stack([torch.kron(torch.kron(left, block), right) for block in local])


def conjugate_by_gate(
    operator: torch.Tensor, op: GateOp, n_qubits: int
) -> torch.Tensor:
    """Return ``g^dag O g`` for one gate on adjacent qubits, batched over ``E``.

    Both products act directly on the row and column qubit indices of the
    contiguous ``(E, d, d)`` tensor, so no conjugate-transposed copies of the
    dense operator are made.
    """
    ensemble = operator.shape[0]
    first = op.qubits[0]
    width = 2 ** len(op.qubits)
    left = 2**first
    right = 2 ** (n_qubits - first - len(op.qubits))
    gate = op.matrix.to(operator)
    # (O g)_{r, a i c} = sum_j O_{r, a j c} g_{j i}
    columns = operator.reshape(ensemble, -1, left, width, right)
    operator = torch.einsum("erajc,eji->eraic", columns, gate)
    # (g^dag X)_{a i c, s} = sum_j conj(g_{j i}) X_{a j c, s}
    rows = operator.reshape(ensemble, left, width, right, -1)
    operator = torch.einsum("eji,eajcs->eaics", gate.conj(), rows)
    return operator.reshape(ensemble, 2**n_qubits, 2**n_qubits)


def _basis_permutation(op: GateOp, n_qubits: int) -> torch.Tensor | None:
    """Basis-index permutation ``p`` with ``g|b> = |p[b]>`` if ``g`` is the same CNOT for every member."""
    if len(op.qubits) != 2 or not torch.equal(
        op.matrix, CNOT.to(op.matrix).expand_as(op.matrix)
    ):
        return None
    indices = torch.arange(2**n_qubits, device=op.matrix.device)
    control_bit = 1 << (n_qubits - 1 - op.qubits[0])
    target_bit = 1 << (n_qubits - 1 - op.qubits[1])
    return torch.where(indices & control_bit != 0, indices ^ target_bit, indices)


def conjugate_by_layer(
    operator: torch.Tensor, layer: list[GateOp], n_qubits: int
) -> torch.Tensor:
    """Return ``G^dag O G`` where ``G`` applies the layer's gates in list order.

    Consecutive CNOTs (the ``hea`` and ``clifford`` ladders) form one basis
    permutation ``P``; ``P^dag O P`` is then a gather of rows and columns,
    ``(P^T O P)_{b c} = O_{p[b], p[c]}``, instead of eleven dense conjugations.
    """
    pending: torch.Tensor | None = None  # composite permutation of trailing CNOTs

    def flush(current: torch.Tensor) -> torch.Tensor:
        if pending is None:
            return current
        return current[:, pending][:, :, pending]

    for op in reversed(layer):
        permutation = _basis_permutation(op, n_qubits)
        if permutation is not None:
            # Walking backwards in time: G = ... g_k P_later, so the composite
            # basis map applies this gate first, then the later ones.
            pending = permutation if pending is None else pending[permutation]
            continue
        operator = flush(operator)
        pending = None
        operator = conjugate_by_gate(operator, op, n_qubits)
    return flush(operator)


def heisenberg(operator: torch.Tensor, circuit: Circuit, n_qubits: int) -> torch.Tensor:
    """Return ``U^dag O U`` for a circuit given in time order."""
    for layer in reversed(circuit):
        operator = conjugate_by_layer(operator, layer, n_qubits)
    return operator


def dense_unitary(circuit: Circuit, n_qubits: int, ensemble_size: int) -> torch.Tensor:
    """Return the dense ``U`` of shape ``(E, d, d)`` (columns are ``U |b>``)."""
    dim = 2**n_qubits
    identity = torch.eye(dim, dtype=torch.complex128).expand(ensemble_size, dim, dim)
    return apply_circuit(identity.clone(), circuit, n_qubits).transpose(-1, -2)


def measured_operator(
    circuit: Circuit, n_qubits: int, ensemble_size: int
) -> torch.Tensor:
    """``Z_U = U^dag Z_0 U`` (Eq. 5 notation), shape ``(E, d, d)``."""
    z0 = (
        single_site_operator(PAULI_Z, 0, n_qubits).expand(ensemble_size, -1, -1).clone()
    )
    return heisenberg(z0, circuit, n_qubits)


def universal_attack(
    circuit: Circuit, n_qubits: int, ensemble_size: int
) -> torch.Tensor:
    """Perfect strong universal attack ``W_univ = U^dag X_0 U`` (Eq. 16), shape ``(E, d, d)``."""
    x0 = (
        single_site_operator(PAULI_X, 0, n_qubits).expand(ensemble_size, -1, -1).clone()
    )
    return heisenberg(x0, circuit, n_qubits)


def choi_matrix_across_cut(
    operator: torch.Tensor, n_qubits: int, cut: int
) -> torch.Tensor:
    """Reshape the normalised Choi vector of ``O`` (Eq. 14) into a matrix across a cut.

    Site ``i`` of the Choi state is the pair (output qubit ``i``, input qubit
    ``i``); the cut separates sites ``[0, cut)`` from ``[cut, n)``.

    Returns
    -------
    torch.Tensor
        ``(E, 4**cut, 4**(n - cut))`` with unit Frobenius norm per member.
    """
    ensemble = operator.shape[0]
    tensor = operator.reshape(ensemble, *([2] * (2 * n_qubits)))
    interleaved = [0]
    for site in range(n_qubits):
        interleaved += [1 + site, 1 + n_qubits + site]
    tensor = tensor.permute(*interleaved)
    matrix = tensor.reshape(ensemble, 4**cut, 4 ** (n_qubits - cut))
    norm = torch.linalg.matrix_norm(matrix, ord="fro", dim=(-2, -1))
    return matrix / norm[:, None, None]


def schmidt_probabilities(matrix: torch.Tensor) -> torch.Tensor:
    """Squared Schmidt coefficients from the Gram matrix of the smaller side."""
    if matrix.shape[-2] <= matrix.shape[-1]:
        gram = matrix @ matrix.conj().transpose(-1, -2)
    else:
        gram = matrix.conj().transpose(-1, -2) @ matrix
    eigenvalues = torch.linalg.eigvalsh(gram).clamp_min(0.0)
    return eigenvalues / eigenvalues.sum(-1, keepdim=True)


def renyi_entropies_bits(probabilities: torch.Tensor) -> dict[str, torch.Tensor]:
    """Von Neumann (``S1``) and Renyi-2 (``S2``) entropies in bits (Eq. 15)."""
    positive = probabilities.clamp_min(torch.finfo(probabilities.dtype).tiny)
    von_neumann = -(probabilities * torch.log2(positive)).sum(-1)
    renyi2 = -torch.log2((probabilities**2).sum(-1))
    return {"S1": von_neumann, "S2": renyi2}


def local_operator_entanglement(
    operator: torch.Tensor, n_qubits: int, cuts: list[int]
) -> dict[str, torch.Tensor]:
    """LOE of a dense operator across the requested contiguous cuts.

    Parameters
    ----------
    operator : torch.Tensor
        ``(E, d, d)``.
    n_qubits : int
        Number of qubits.
    cuts : list of int
        Cut positions in ``[1, n - 1]``.

    Returns
    -------
    dict
        ``"S1"`` and ``"S2"``: tensors of shape ``(E, len(cuts))`` in bits.
    """
    per_cut = {"S1": [], "S2": []}
    for cut in cuts:
        if not 1 <= cut <= n_qubits - 1:
            raise ValueError(f"Cut {cut} outside [1, {n_qubits - 1}]")
        probabilities = schmidt_probabilities(
            choi_matrix_across_cut(operator, n_qubits, cut)
        )
        entropies = renyi_entropies_bits(probabilities)
        for key in per_cut:
            per_cut[key].append(entropies[key])
    return {key: torch.stack(values, -1) for key, values in per_cut.items()}


def commutator_norm_squared(
    measured: torch.Tensor, attack: torch.Tensor
) -> torch.Tensor:
    """``<[Z_U, W]^dag [Z_U, W]>`` over the maximally mixed state, i.e. ``||[Z_U, W]||_F^2 / d``.

    This is the numerator of Thm. 2 (Eq. 11); for local ``W`` it equals
    ``2 - (2/d) Re tr(Z_U W^dag Z_U W)``, the OTOC form of Eq. 76.
    """
    dim = measured.shape[-1]
    commutator = measured @ attack - attack @ measured
    return (commutator.abs() ** 2).sum((-2, -1)) / dim


def otoc_real_part(measured: torch.Tensor, attack: torch.Tensor) -> torch.Tensor:
    """``(1/d) Re tr(Z_U W^dag Z_U W)`` (Eq. 76)."""
    dim = measured.shape[-1]
    product = measured @ attack.conj().transpose(-1, -2) @ measured @ attack
    return torch.diagonal(product, dim1=-2, dim2=-1).sum(-1).real / dim


def theorem2_bound(
    commutator_term: torch.Tensor, dim: int, delta: float
) -> torch.Tensor:
    """Right-hand side of Thm. 2, Eq. 11: ``<[Z_U,W]^2> / ((d + 1) delta^2)``."""
    return commutator_term / ((dim + 1) * delta**2)


def theorem3_bounds(
    renyi2_nats: torch.Tensor, n_qubits: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lower and upper bounds of Thm. 3, Eq. 17, from ``S2`` in nats (max over cuts)."""
    lower = 1 - torch.exp(-0.5 * renyi2_nats)
    upper = 1 - torch.exp(-n_qubits * renyi2_nats)
    return lower, upper


BITS_TO_NATS = math.log(2.0)
