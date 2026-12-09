"""Butterfly RBS circuit simulators for arXiv:2606.03517.

Circuit (paper Sec. II A, Fig. 1), for ``n = 4 * 2**k`` qubits:

1. every 4-qubit block starts in the magic state ``(|0011> + |1100>)/sqrt(2)``
   (Eq. 1-2);
2. ``RY(2*pi*x_i)`` on qubit ``i`` (Eq. 3);
3. ``log2(n)`` Butterfly layers of RBS gates (Eq. 4); layer ``l`` pairs qubits
   at distance ``2**l``.

All gates are real, so states and density matrices are real tensors.

Two simulators are provided:

- :func:`statevector_final_state` keeps the full ``2**n`` amplitudes. It is the
  reference used by the gradient check and by the tests.
- :func:`local_z_expectations` is exact for single-qubit ``<Z_i>`` readout and
  costs ``O(n log n)``. It uses the fact that two qubits coupled by a Butterfly
  gate at distance >= 4 belong to blocks that have not interacted before, so
  their joint state is the product of their single-qubit reduced density
  matrices. The first two layers act inside the 4-qubit magic-state blocks and
  are simulated exactly on 16 amplitudes. This is not a paper statement; the
  tests check it against the full statevector.

Qubit 0 is the most significant bit of a basis-state index.
"""

from __future__ import annotations

import math

import torch

BLOCK_SIZE = 4
# Gate pairs of the first two Butterfly layers inside one 4-qubit block.
_BLOCK_LAYER_PAIRS = (((0, 1), (2, 3)), ((0, 2), (1, 3)))


def validate_qubit_count(n_qubits: int) -> None:
    """Check that the Butterfly circuit is defined for ``n_qubits``.

    Parameters
    ----------
    n_qubits : int
        Number of qubits.

    Raises
    ------
    ValueError
        If ``n_qubits`` is not a power of two that is at least 4.
    """
    if n_qubits < BLOCK_SIZE or n_qubits & (n_qubits - 1):
        raise ValueError(
            f"n_qubits must be a power of two >= {BLOCK_SIZE}, got {n_qubits}"
        )


def butterfly_layers(n_qubits: int) -> list[list[tuple[int, int]]]:
    """Return the gate pairs of every Butterfly layer.

    Parameters
    ----------
    n_qubits : int
        Number of qubits (power of two, at least 4).

    Returns
    -------
    list[list[tuple[int, int]]]
        ``log2(n_qubits)`` layers of ``n_qubits / 2`` disjoint pairs. For
        ``n_qubits = 8``: ``(0,1),(2,3),(4,5),(6,7)``, then
        ``(0,2),(1,3),(4,6),(5,7)``, then ``(0,4),(1,5),(2,6),(3,7)``.
    """
    validate_qubit_count(n_qubits)
    layers = []
    stride = 1
    while stride < n_qubits:
        layers.append(
            [
                (base + offset, base + offset + stride)
                for base in range(0, n_qubits, 2 * stride)
                for offset in range(stride)
            ]
        )
        stride *= 2
    return layers


def butterfly_param_count(n_qubits: int) -> int:
    """Return the number of RBS angles, ``(n/2) * log2(n)``.

    Parameters
    ----------
    n_qubits : int
        Number of qubits.

    Returns
    -------
    int
        Number of trainable angles of the full Butterfly circuit.
    """
    validate_qubit_count(n_qubits)
    return (n_qubits // 2) * int(math.log2(n_qubits))


def magic_block_state(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Return the 4-qubit magic state ``(|0011> + |1100>)/sqrt(2)``.

    Parameters
    ----------
    dtype : torch.dtype
        Floating dtype of the amplitudes.
    device : torch.device
        Device of the returned tensor.

    Returns
    -------
    torch.Tensor
        Amplitudes of shape ``(16,)``.
    """
    state = torch.zeros(2**BLOCK_SIZE, dtype=dtype, device=device)
    state[0b0011] = state[0b1100] = 1.0 / math.sqrt(2.0)
    return state


def rbs_matrices(angles: torch.Tensor) -> torch.Tensor:
    """Build RBS matrices (paper Eq. 4) for a tensor of angles.

    Parameters
    ----------
    angles : torch.Tensor
        Angles of any shape ``S``.

    Returns
    -------
    torch.Tensor
        Shape ``S + (4, 4)``; basis order ``|00>, |01>, |10>, |11>``.
    """
    cos, sin = torch.cos(angles), torch.sin(angles)
    one, zero = torch.ones_like(cos), torch.zeros_like(cos)
    rows = [
        torch.stack([one, zero, zero, zero], dim=-1),
        torch.stack([zero, cos, -sin, zero], dim=-1),
        torch.stack([zero, sin, cos, zero], dim=-1),
        torch.stack([zero, zero, zero, one], dim=-1),
    ]
    return torch.stack(rows, dim=-2)


def _ry_matrices(inputs: torch.Tensor) -> torch.Tensor:
    """Return ``RY(2*pi*x)`` matrices, shape ``inputs.shape + (2, 2)``."""
    half_angle = math.pi * inputs
    cos, sin = torch.cos(half_angle), torch.sin(half_angle)
    return torch.stack(
        [torch.stack([cos, -sin], dim=-1), torch.stack([sin, cos], dim=-1)], dim=-2
    )


def _check_inputs(inputs: torch.Tensor, layer_angles: list[torch.Tensor]) -> int:
    """Validate shapes and return the qubit count."""
    if inputs.dim() != 2:
        raise ValueError(
            f"inputs must have shape (batch, n_qubits), got {inputs.shape}"
        )
    n_qubits = inputs.shape[1]
    validate_qubit_count(n_qubits)
    max_layers = int(math.log2(n_qubits))
    if len(layer_angles) > max_layers:
        raise ValueError(
            f"{len(layer_angles)} layers given, but {n_qubits} qubits allow {max_layers}"
        )
    for index, angles in enumerate(layer_angles):
        if angles.shape != (n_qubits // 2,):
            raise ValueError(
                f"layer {index} needs {n_qubits // 2} angles, got shape {angles.shape}"
            )
    return n_qubits


# ---------------------------------------------------------------------------
# Full statevector reference
# ---------------------------------------------------------------------------


def statevector_final_state(
    inputs: torch.Tensor, layer_angles: list[torch.Tensor]
) -> torch.Tensor:
    """Simulate the circuit on the full ``2**n`` statevector.

    Parameters
    ----------
    inputs : torch.Tensor
        Encoded features, shape ``(batch, n_qubits)``.
    layer_angles : list[torch.Tensor]
        Angles of the first ``len(layer_angles)`` Butterfly layers, each of
        shape ``(n_qubits / 2,)``. Layers that are not listed are not applied.

    Returns
    -------
    torch.Tensor
        Real amplitudes of shape ``(batch,) + (2,) * n_qubits``.
    """
    n_qubits = _check_inputs(inputs, layer_angles)
    batch = inputs.shape[0]
    block = magic_block_state(inputs.dtype, inputs.device)
    product = block
    for _ in range(n_qubits // BLOCK_SIZE - 1):
        product = torch.kron(product, block)
    state = product.reshape([1] + [2] * n_qubits).expand([batch] + [2] * n_qubits)

    ry = _ry_matrices(inputs)  # (batch, n_qubits, 2, 2)
    for qubit in range(n_qubits):
        moved = state.movedim(qubit + 1, 1)
        shape = moved.shape
        rotated = torch.einsum(
            "bij,bjr->bir", ry[:, qubit], moved.reshape(batch, 2, -1)
        )
        state = rotated.reshape(shape).movedim(1, qubit + 1)

    pairs_per_layer = butterfly_layers(n_qubits)
    for pairs, angles in zip(pairs_per_layer, layer_angles):
        for gate_index, (first, second) in enumerate(pairs):
            cos, sin = torch.cos(angles[gate_index]), torch.sin(angles[gate_index])
            moved = state.movedim((first + 1, second + 1), (1, 2))
            amp01, amp10 = moved[:, 0, 1], moved[:, 1, 0]
            # RBS only mixes |01> and |10> (Eq. 4).
            updated = torch.stack(
                [
                    torch.stack([moved[:, 0, 0], cos * amp01 - sin * amp10], dim=1),
                    torch.stack([sin * amp01 + cos * amp10, moved[:, 1, 1]], dim=1),
                ],
                dim=1,
            )
            state = updated.movedim((1, 2), (first + 1, second + 1))
    return state


def z_expectations_from_state(state: torch.Tensor) -> torch.Tensor:
    """Return ``<Z_i>`` for every qubit of a real statevector.

    Parameters
    ----------
    state : torch.Tensor
        Amplitudes of shape ``(batch,) + (2,) * n_qubits``.

    Returns
    -------
    torch.Tensor
        Shape ``(batch, n_qubits)``.
    """
    batch = state.shape[0]
    n_qubits = state.dim() - 1
    probabilities = state.pow(2)
    expectations = []
    for qubit in range(n_qubits):
        marginal = probabilities.movedim(qubit + 1, 1).reshape(batch, 2, -1).sum(-1)
        expectations.append(marginal[:, 0] - marginal[:, 1])
    return torch.stack(expectations, dim=1)


def parity_expectation_from_state(state: torch.Tensor) -> torch.Tensor:
    """Return the global parity ``<Z^(x n)>`` of a real statevector.

    Parameters
    ----------
    state : torch.Tensor
        Amplitudes of shape ``(batch,) + (2,) * n_qubits``.

    Returns
    -------
    torch.Tensor
        Shape ``(batch,)``.
    """
    batch = state.shape[0]
    n_qubits = state.dim() - 1
    indices = torch.arange(2**n_qubits, device=state.device)
    hamming_weight = torch.zeros_like(indices)
    for bit in range(n_qubits):
        hamming_weight += (indices >> bit) & 1
    signs = (1 - 2 * (hamming_weight % 2)).to(state.dtype)
    return (state.pow(2).reshape(batch, -1) * signs).sum(-1)


def statevector_z_expectations(
    inputs: torch.Tensor, layer_angles: list[torch.Tensor]
) -> torch.Tensor:
    """Return per-qubit ``<Z_i>`` from the full statevector simulation.

    Parameters
    ----------
    inputs : torch.Tensor
        Encoded features, shape ``(batch, n_qubits)``.
    layer_angles : list[torch.Tensor]
        Angles of the applied Butterfly layers.

    Returns
    -------
    torch.Tensor
        Shape ``(batch, n_qubits)``.
    """
    return z_expectations_from_state(statevector_final_state(inputs, layer_angles))


# ---------------------------------------------------------------------------
# Exact single-qubit-readout simulator
# ---------------------------------------------------------------------------


def _kron_batched(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Kronecker product over the last two dimensions of batched matrices."""
    rows = left.shape[-2] * right.shape[-2]
    cols = left.shape[-1] * right.shape[-1]
    product = torch.einsum("...ij,...kl->...ikjl", left, right)
    return product.reshape(*product.shape[:-4], rows, cols)


def _swap_middle_qubits(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Permutation of a 4-qubit register that swaps qubits 1 and 2."""
    permutation = torch.zeros(16, 16, dtype=dtype, device=device)
    for index in range(16):
        bits = [(index >> shift) & 1 for shift in (3, 2, 1, 0)]
        swapped = (bits[0] << 3) | (bits[2] << 2) | (bits[1] << 1) | bits[3]
        permutation[swapped, index] = 1.0
    return permutation


def _block_layer_unitaries(
    block_angles: torch.Tensor, layer_index: int
) -> torch.Tensor:
    """Unitary of Butterfly layer 0 or 1 on one 4-qubit block.

    ``block_angles`` has shape ``(blocks, 2)``; the result ``(blocks, 16, 16)``.
    """
    gates = rbs_matrices(block_angles)  # (blocks, 2, 4, 4)
    unitary = _kron_batched(gates[:, 0], gates[:, 1])
    if layer_index == 1:
        # Pairs (0,2),(1,3): conjugate the (0,1),(2,3) layout by a 1<->2 swap.
        swap = _swap_middle_qubits(block_angles.dtype, block_angles.device)
        unitary = swap @ unitary @ swap
    return unitary


def _pair_depolarizing_operators(
    pair: tuple[int, int], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    """The 16 two-qubit Pauli operators on ``pair`` of a 4-qubit block.

    ``Y`` is replaced by the real matrix ``[[0, -1], [1, 0]]``; ``Y rho Y`` and
    ``M rho M^T`` coincide, so real density matrices stay real.
    """
    identity = torch.eye(2, dtype=dtype, device=device)
    paulis = [
        identity,
        torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=dtype, device=device),
        torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=dtype, device=device),
        torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=dtype, device=device),
    ]
    operators = []
    for first in paulis:
        for second in paulis:
            factors = [identity] * BLOCK_SIZE
            factors[pair[0]], factors[pair[1]] = first, second
            operator = factors[0]
            for factor in factors[1:]:
                operator = torch.kron(operator, factor)
            operators.append(operator)
    return torch.stack(operators)


def _single_qubit_states_from_block(block_density: torch.Tensor) -> torch.Tensor:
    """Reduce 4-qubit density matrices ``(m, 16, 16)`` to ``(m, 4, 2, 2)``."""
    count = block_density.shape[0]
    tensor = block_density.reshape(count, 2, 2, 2, 2, 2, 2, 2, 2)
    reduced = [
        torch.einsum("mabcdebcd->mae", tensor),
        torch.einsum("mabcdaecd->mbe", tensor),
        torch.einsum("mabcdabed->mce", tensor),
        torch.einsum("mabcdabce->mde", tensor),
    ]
    return torch.stack(reduced, dim=1)


def local_single_qubit_states(
    inputs: torch.Tensor,
    layer_angles: list[torch.Tensor],
    depolarizing_probability: float = 0.0,
) -> torch.Tensor:
    """Return every single-qubit reduced density matrix after the circuit.

    Parameters
    ----------
    inputs : torch.Tensor
        Encoded features, shape ``(batch, n_qubits)``.
    layer_angles : list[torch.Tensor]
        Angles of the first ``len(layer_angles)`` Butterfly layers.
    depolarizing_probability : float
        Probability of a two-qubit depolarising channel applied after every
        RBS gate. State preparation and encoding are noise-free. Default
        value is 0.0.

    Returns
    -------
    torch.Tensor
        Real density matrices of shape ``(batch, n_qubits, 2, 2)``.
    """
    n_qubits = _check_inputs(inputs, layer_angles)
    batch = inputs.shape[0]
    blocks = n_qubits // BLOCK_SIZE
    dtype, device = inputs.dtype, inputs.device
    noise = float(depolarizing_probability)
    if not 0.0 <= noise <= 1.0:
        raise ValueError(f"depolarizing_probability must be in [0, 1], got {noise}")

    # Layers 0 and 1 act inside the magic-state blocks: exact 4-qubit simulation.
    ry = _ry_matrices(inputs.reshape(batch * blocks, BLOCK_SIZE))
    encoder = _kron_batched(
        _kron_batched(ry[:, 0], ry[:, 1]), _kron_batched(ry[:, 2], ry[:, 3])
    )
    amplitudes = encoder @ magic_block_state(dtype, device)
    density = amplitudes.unsqueeze(-1) * amplitudes.unsqueeze(-2)
    for layer_index, angles in enumerate(layer_angles[:2]):
        block_angles = angles.reshape(blocks, 2)
        unitary = _block_layer_unitaries(block_angles, layer_index)
        unitary = unitary.unsqueeze(0).expand(batch, blocks, 16, 16)
        unitary = unitary.reshape(batch * blocks, 16, 16)
        density = unitary @ density @ unitary.transpose(-1, -2)
        if noise > 0.0:
            for pair in _BLOCK_LAYER_PAIRS[layer_index]:
                operators = _pair_depolarizing_operators(pair, dtype, device)
                twirled = torch.einsum(
                    "kij,mjl,knl->min", operators, density, operators
                )
                density = (1.0 - noise) * density + (noise / 16.0) * twirled
    states = _single_qubit_states_from_block(density).reshape(batch, n_qubits, 2, 2)

    # Layers >= 2 couple qubits of blocks that have not interacted, so the
    # two-qubit input state of every gate is a product state.
    pairs_per_layer = butterfly_layers(n_qubits)
    for layer_index in range(2, len(layer_angles)):
        pairs = pairs_per_layer[layer_index]
        first = torch.tensor([pair[0] for pair in pairs], device=device)
        second = torch.tensor([pair[1] for pair in pairs], device=device)
        joint = _kron_batched(states[:, first], states[:, second])
        gates = rbs_matrices(layer_angles[layer_index])  # (pairs, 4, 4)
        joint = gates @ joint @ gates.transpose(-1, -2)
        if noise > 0.0:
            mixed = torch.eye(4, dtype=dtype, device=device) / 4.0
            joint = (1.0 - noise) * joint + noise * mixed
        joint = joint.reshape(batch, len(pairs), 2, 2, 2, 2)
        updated = states.clone()
        updated[:, first] = torch.einsum("bpikjk->bpij", joint)
        updated[:, second] = torch.einsum("bpkikj->bpij", joint)
        states = updated
    return states


def local_z_expectations(
    inputs: torch.Tensor,
    layer_angles: list[torch.Tensor],
    depolarizing_probability: float = 0.0,
) -> torch.Tensor:
    """Return per-qubit ``<Z_i>`` with the exact ``O(n log n)`` simulator.

    Parameters
    ----------
    inputs : torch.Tensor
        Encoded features, shape ``(batch, n_qubits)``.
    layer_angles : list[torch.Tensor]
        Angles of the applied Butterfly layers.
    depolarizing_probability : float
        Two-qubit depolarising probability per RBS gate. Default value is 0.0.

    Returns
    -------
    torch.Tensor
        Shape ``(batch, n_qubits)``.
    """
    states = local_single_qubit_states(inputs, layer_angles, depolarizing_probability)
    return states[..., 0, 0] - states[..., 1, 1]


def sample_z_expectations(
    expectations: torch.Tensor, shots: int, generator: torch.Generator
) -> torch.Tensor:
    """Replace exact ``<Z_i>`` by finite-shot estimates.

    Each qubit's outcome count is drawn from its own binomial marginal. The
    correlations between qubits of one shot are not reproduced; they do not
    change the mean or variance of any single ``<Z_i>`` estimate.

    Parameters
    ----------
    expectations : torch.Tensor
        Exact expectation values in ``[-1, 1]``.
    shots : int
        Number of measurement shots per circuit.
    generator : torch.Generator
        Random generator used for sampling.

    Returns
    -------
    torch.Tensor
        Estimated expectation values, same shape as ``expectations``.
    """
    if shots <= 0:
        raise ValueError(f"shots must be positive, got {shots}")
    probability_zero = ((1.0 + expectations) / 2.0).clamp(0.0, 1.0).detach().cpu()
    counts = torch.binomial(
        torch.full_like(probability_zero, float(shots)),
        probability_zero,
        generator=generator,
    )
    return (2.0 * counts / shots - 1.0).to(expectations.device, expectations.dtype)
