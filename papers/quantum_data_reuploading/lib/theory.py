"""Numerical checks of the paper's constructions (arXiv:2509.18530, Secs. 3.1, 3.3).

Two constructions are tested against exact simulation:

* The untrained polynomial circuit of Eq. (27): Rz rotations on a signal qubit that
  starts in ``|+>``, whose output tends to a chosen polynomial in ``lambda`` as the
  rotation scale ``Delta`` goes to zero (Fig. 5b).
* The weak-upload simulation bound of Eq. (26): replacing every data-dependent
  rotation of a classical re-uploading circuit by ``N`` weak uploads changes the
  output state by at most ``6 * sum_j t_j**2 / N_j`` in trace norm.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import torch

from .quantum import (
    batched_kron,
    bloch_vector,
    complex_dtype_for,
    density_from_bloch,
    pauli_matrices,
    restricted_layer,
    reupload_layer,
    signal_state_density,
    single_parameter_input_density,
)


def rz_unitary(angle: float, real_dtype: torch.dtype) -> torch.Tensor:
    """Return ``Rz(angle) = diag(exp(-i angle / 2), exp(i angle / 2))``.

    A Bloch vector rotates by ``angle`` about the z axis (Eq. 5).

    Parameters
    ----------
    angle : float
        Rotation angle in radians.
    real_dtype : torch.dtype
        Real dtype that selects the complex precision.

    Returns
    -------
    torch.Tensor
        Unitary of shape ``(2, 2)``.
    """
    phase = torch.tensor(angle / 2.0, dtype=real_dtype)
    return torch.diag(torch.stack([torch.exp(-1j * phase), torch.exp(1j * phase)])).to(
        complex_dtype_for(real_dtype)
    )


def constructive_polynomial_outputs(
    coefficients_ascending: list[float],
    delta: float,
    lambdas: torch.Tensor,
) -> torch.Tensor:
    """Evaluate the untrained circuit of Eq. (27) on ``lambda`` values.

    The parameters are ``theta(v; Delta) = (v_{L+1} Delta, ..., v_2 Delta,
    e_2 / Delta, v_1)``: layer ``l`` rotates by ``v_{L+2-l} Delta``, the readout
    weights are ``e_2 / Delta`` (the Pauli-Y expectation over ``Delta``) and the
    bias is ``v_1``. The signal qubit starts in ``|+>`` (Sec. 3.1). As
    ``Delta -> 0`` the output tends to ``sum_i v_i lambda^(i-1)``.

    Parameters
    ----------
    coefficients_ascending : list of float
        Polynomial coefficients ``v_1, ..., v_{L+1}`` in ascending degree.
    delta : float
        Rotation scale ``Delta`` of Eq. (27).
    lambdas : torch.Tensor
        Points in ``[-1, 1]`` of shape ``(N,)`` and real dtype.

    Returns
    -------
    torch.Tensor
        Circuit outputs of shape ``(N,)``.
    """
    layers = len(coefficients_ascending) - 1
    dtype = lambdas.dtype
    input_states = single_parameter_input_density(lambdas)
    signal = signal_state_density("plus", lambdas.shape[0], dtype, lambdas.device)
    for layer in range(1, layers + 1):
        angle = coefficients_ascending[layers + 1 - layer] * delta
        signal = restricted_layer(signal, input_states, rz_unitary(angle, dtype))
    return bloch_vector(signal)[:, 1] / delta + coefficients_ascending[0]


def polynomial_values(
    coefficients_ascending: list[float], lambdas: torch.Tensor
) -> torch.Tensor:
    """Evaluate ``sum_i v_i lambda^(i-1)``.

    Parameters
    ----------
    coefficients_ascending : list of float
        Coefficients in ascending degree.
    lambdas : torch.Tensor
        Evaluation points.

    Returns
    -------
    torch.Tensor
        Polynomial values with the shape of ``lambdas``.
    """
    return sum(
        coefficient * lambdas**power
        for power, coefficient in enumerate(coefficients_ascending)
    )


def generalized_pauli(index: int, qubits: int, real_dtype: torch.dtype) -> torch.Tensor:
    """Return the generalized Pauli ``W_alpha`` for ``alpha = index`` (Eq. 10).

    ``index`` is read in base 4 with one digit per qubit (0 = I, 1 = X, 2 = Y,
    3 = Z), so ``1 <= index <= 4**qubits - 1`` excludes the identity.

    Parameters
    ----------
    index : int
        Pauli index.
    qubits : int
        Number of qubits ``n``.
    real_dtype : torch.dtype
        Real dtype that selects the complex precision.

    Returns
    -------
    torch.Tensor
        Hermitian involution of shape ``(2**n, 2**n)``.

    Raises
    ------
    ValueError
        If ``index`` is out of range.
    """
    if not 1 <= index <= 4**qubits - 1:
        raise ValueError(f"index must be in [1, {4**qubits - 1}], got {index}.")
    paulis = pauli_matrices(real_dtype, "cpu")
    digits = [(index // 4**position) % 4 for position in reversed(range(qubits))]
    matrix = paulis[digits[0]]
    for digit in digits[1:]:
        matrix = torch.kron(matrix, paulis[digit])
    return matrix


def random_density_matrices(
    count: int, dimension: int, generator: torch.Generator, real_dtype: torch.dtype
) -> torch.Tensor:
    """Draw random mixed states ``G G^dagger / tr(G G^dagger)`` (Ginibre).

    Parameters
    ----------
    count : int
        Number of states.
    dimension : int
        Hilbert-space dimension.
    generator : torch.Generator
        CPU random generator.
    real_dtype : torch.dtype
        Real dtype that selects the complex precision.

    Returns
    -------
    torch.Tensor
        Density matrices of shape ``(count, dimension, dimension)``.
    """
    real = torch.randn(
        count, dimension, dimension, generator=generator, dtype=real_dtype
    )
    imaginary = torch.randn(
        count, dimension, dimension, generator=generator, dtype=real_dtype
    )
    ginibre = torch.complex(real, imaginary)
    density = ginibre @ ginibre.conj().transpose(1, 2)
    trace = torch.einsum("nii->n", density).real
    return density / trace[:, None, None]


@dataclass
class ClassicalRotation:
    """One data-dependent rotation ``exp(-i t lambda_alpha S_i)`` (Eq. 19).

    Attributes
    ----------
    angle : float
        Rotation parameter ``t``.
    pauli_index : int
        Generalized-Pauli index ``alpha`` of the input register.
    signal_axis : int
        Signal Pauli ``i`` in ``{1, 2, 3}`` (X, Y, Z).
    """

    angle: float
    pauli_index: int
    signal_axis: int


def trace_norm(matrices: torch.Tensor) -> torch.Tensor:
    """Return the trace norm of Hermitian matrices (sum of absolute eigenvalues).

    Parameters
    ----------
    matrices : torch.Tensor
        Hermitian matrices of shape ``(N, d, d)``.

    Returns
    -------
    torch.Tensor
        Trace norms of shape ``(N,)``.
    """
    return torch.linalg.eigvalsh(matrices).abs().sum(dim=-1)


def simulate_weak_upload_circuit(
    rotations: list[ClassicalRotation],
    signal_unitaries: list[torch.Tensor],
    uploads_per_rotation: list[int],
    input_states: torch.Tensor,
    qubits: int,
    initial_signal: torch.Tensor,
) -> torch.Tensor:
    """Run the quantum re-uploading circuit that simulates Eq. (24).

    Every rotation ``j`` is replaced by ``N_j`` uploads of angle ``t_j / N_j``
    with a fresh copy of the input each time; single-qubit unitaries sit between
    rotations (``len(signal_unitaries) = len(rotations) + 1``).

    Parameters
    ----------
    rotations : list of ClassicalRotation
        The data-dependent rotations ``R^(t_j)_{alpha_j, i_j}``.
    signal_unitaries : list of torch.Tensor
        Input-independent single-qubit unitaries ``V^(0), ..., V^(M)``.
    uploads_per_rotation : list of int
        ``N_j`` for every rotation.
    input_states : torch.Tensor
        Input density matrices of shape ``(N, 2**qubits, 2**qubits)``.
    qubits : int
        Number of input qubits ``n``.
    initial_signal : torch.Tensor
        Initial signal states of shape ``(N, 2, 2)``.

    Returns
    -------
    torch.Tensor
        Final signal states of shape ``(N, 2, 2)``.
    """
    dtype = input_states.real.dtype
    paulis = pauli_matrices(dtype, "cpu")
    signal = _conjugate(initial_signal, signal_unitaries[0])
    for rotation, uploads, unitary in zip(
        rotations, uploads_per_rotation, signal_unitaries[1:], strict=True
    ):
        pauli_w = generalized_pauli(rotation.pauli_index, qubits, dtype)
        delta = rotation.angle / uploads
        upload = torch.linalg.matrix_exp(
            -1j * delta * torch.kron(paulis[rotation.signal_axis], pauli_w)
        )
        for _ in range(uploads):
            signal = reupload_layer(signal, input_states, upload)
        signal = _conjugate(signal, unitary)
    return signal


def ideal_classical_circuit(
    rotations: list[ClassicalRotation],
    signal_unitaries: list[torch.Tensor],
    input_states: torch.Tensor,
    qubits: int,
    initial_signal: torch.Tensor,
) -> torch.Tensor:
    """Run the classical re-uploading circuit ``C_theta(lambda(rho))`` of Eq. (24).

    Parameters
    ----------
    rotations : list of ClassicalRotation
        The data-dependent rotations; ``lambda_alpha = tr(rho W_alpha)``.
    signal_unitaries : list of torch.Tensor
        Input-independent single-qubit unitaries ``V^(0), ..., V^(M)``.
    input_states : torch.Tensor
        Input density matrices, used only through ``lambda_alpha``.
    qubits : int
        Number of input qubits ``n``.
    initial_signal : torch.Tensor
        Initial signal states of shape ``(N, 2, 2)``.

    Returns
    -------
    torch.Tensor
        Final signal states of shape ``(N, 2, 2)``.
    """
    dtype = input_states.real.dtype
    paulis = pauli_matrices(dtype, "cpu")
    signal = _conjugate(initial_signal, signal_unitaries[0])
    for rotation, unitary in zip(rotations, signal_unitaries[1:], strict=True):
        pauli_w = generalized_pauli(rotation.pauli_index, qubits, dtype)
        lam = torch.einsum("nij,ji->n", input_states, pauli_w).real
        generator = paulis[rotation.signal_axis]
        # exp(-i t lambda S) = cos(t lambda) I - i sin(t lambda) S for S^2 = I.
        angle = rotation.angle * lam
        cosine = torch.cos(angle)[:, None, None].to(signal.dtype)
        sine = torch.sin(angle)[:, None, None].to(signal.dtype)
        identity = torch.eye(2, dtype=signal.dtype)
        rotation_matrix = cosine * identity - 1j * sine * generator
        signal = rotation_matrix @ signal @ rotation_matrix.conj().transpose(1, 2)
        signal = _conjugate(signal, unitary)
    return signal


def _conjugate(states: torch.Tensor, unitary: torch.Tensor) -> torch.Tensor:
    return unitary @ states @ unitary.conj().T


def weak_upload_bound(
    rotations: list[ClassicalRotation], uploads_per_rotation: list[int]
) -> float:
    """Return the right-hand side of Eq. (26): ``6 * sum_j t_j^2 / N_j``.

    Parameters
    ----------
    rotations : list of ClassicalRotation
        The data-dependent rotations.
    uploads_per_rotation : list of int
        ``N_j`` for every rotation.

    Returns
    -------
    float
        The claimed bound on the trace-norm simulation error.
    """
    return 6.0 * sum(
        rotation.angle**2 / uploads
        for rotation, uploads in zip(rotations, uploads_per_rotation, strict=True)
    )


def random_su2(generator: torch.Generator, real_dtype: torch.dtype) -> torch.Tensor:
    """Draw a random single-qubit unitary from ``exp(iH)`` with Gaussian ``H``.

    Parameters
    ----------
    generator : torch.Generator
        CPU random generator.
    real_dtype : torch.dtype
        Real dtype that selects the complex precision.

    Returns
    -------
    torch.Tensor
        Unitary of shape ``(2, 2)``.
    """
    coefficients = torch.randn(3, generator=generator, dtype=real_dtype)
    _, sigma_x, sigma_y, sigma_z = pauli_matrices(real_dtype, "cpu")
    generator_matrix = (
        coefficients[0] * sigma_x
        + coefficients[1] * sigma_y
        + coefficients[2] * sigma_z
    )
    return torch.linalg.matrix_exp(1j * generator_matrix)


def weak_upload_error_curve(
    qubits: int,
    rotation_angles: list[float],
    multipliers: list[int],
    state_count: int,
    seed: int,
    real_dtype: torch.dtype = torch.float64,
) -> list[dict[str, float]]:
    """Measure the Eq. (26) simulation error against its bound.

    A random classical circuit with the given rotation angles is simulated with
    ``N_j = ceil(abs(t_j)) * k`` uploads for every ``k`` in ``multipliers``. The
    error is the largest trace-norm distance over random mixed input states and
    over several initial signal states.

    Parameters
    ----------
    qubits : int
        Number of input qubits ``n``.
    rotation_angles : list of float
        The angles ``t_j`` of the data-dependent rotations.
    multipliers : list of int
        Factors ``k`` that scale the minimum uploads ``ceil(abs(t_j))``.
    state_count : int
        Number of random input states.
    seed : int
        Seed of the random circuit and states.
    real_dtype : torch.dtype
        Real dtype of the simulation. Default value is ``torch.float64``.

    Returns
    -------
    list of dict
        One entry per multiplier with ``total_uploads``, ``max_trace_norm_error``,
        ``bound`` and ``ratio`` (error over bound).
    """
    generator = torch.Generator().manual_seed(seed)
    dimension = 2**qubits
    inputs = random_density_matrices(state_count, dimension, generator, real_dtype)
    rotations = [
        ClassicalRotation(
            angle=angle,
            pauli_index=int(
                torch.randint(1, 4**qubits, (1,), generator=generator).item()
            ),
            signal_axis=int(torch.randint(1, 4, (1,), generator=generator).item()),
        )
        for angle in rotation_angles
    ]
    unitaries = [random_su2(generator, real_dtype) for _ in range(len(rotations) + 1)]
    initial_blochs = torch.tensor(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.6, 0.0], [0.0, 0.0, 0.0]],
        dtype=real_dtype,
    )
    results = []
    for multiplier in multipliers:
        uploads = [
            max(1, int(torch.ceil(torch.tensor(abs(angle))).item())) * multiplier
            for angle in rotation_angles
        ]
        worst = 0.0
        for bloch in initial_blochs:
            initial = density_from_bloch(bloch.repeat(state_count, 1))
            simulated = simulate_weak_upload_circuit(
                rotations, unitaries, uploads, inputs, qubits, initial
            )
            ideal = ideal_classical_circuit(
                rotations, unitaries, inputs, qubits, initial
            )
            worst = max(worst, trace_norm(simulated - ideal).max().item())
        bound = weak_upload_bound(rotations, uploads)
        results.append(
            {
                "multiplier": multiplier,
                "total_uploads": sum(uploads),
                "max_trace_norm_error": worst,
                "bound": bound,
                "ratio": worst / bound,
            }
        )
    return results


def swap_test_purity(input_states: torch.Tensor) -> torch.Tensor:
    """Estimate ``tr(rho^2)`` with the swap test on two copies of a single-qubit state.

    The circuit is simulated exactly on density matrices: an ancilla in ``|0>``, a
    Hadamard on it, a swap of the two copies controlled by the ancilla, a second
    Hadamard, and a measurement of the ancilla, for which ``P(0) = (1 + tr(rho^2)) / 2``
    (Appendix D). It uses two copies and three qubits: the global-unitary comparator the
    paper contrasts with the re-uploading model at L = 2.

    Parameters
    ----------
    input_states : torch.Tensor
        Single-qubit density matrices of shape ``(N, 2, 2)``.

    Returns
    -------
    torch.Tensor
        The purity estimate ``2 P(0) - 1`` of shape ``(N,)``.
    """
    complex_dtype = input_states.dtype
    real_dtype = input_states.real.dtype
    ancilla = torch.zeros(input_states.shape[0], 2, 2, dtype=complex_dtype)
    ancilla[:, 0, 0] = 1.0
    state = batched_kron(ancilla, batched_kron(input_states, input_states))
    hadamard = torch.tensor([[1, 1], [1, -1]], dtype=complex_dtype) / 2**0.5
    hadamard_on_ancilla = torch.kron(hadamard, torch.eye(4, dtype=complex_dtype))
    controlled_swap = torch.zeros(8, 8, dtype=complex_dtype)
    for ancilla_bit, first, second in itertools.product((0, 1), repeat=3):
        source = 4 * ancilla_bit + 2 * first + second
        # Basis index = 4 * ancilla + 2 * copy_1 + copy_2; swap the copies when ancilla = 1.
        target = 4 * ancilla_bit + (
            2 * second + first if ancilla_bit else 2 * first + second
        )
        controlled_swap[target, source] = 1.0
    unitary = hadamard_on_ancilla @ controlled_swap @ hadamard_on_ancilla
    state = unitary @ state @ unitary.conj().T
    probability_zero = torch.einsum("nii->n", state[:, :4, :4]).real
    return (2.0 * probability_zero - 1.0).to(real_dtype)


__all__ = [
    "ClassicalRotation",
    "constructive_polynomial_outputs",
    "generalized_pauli",
    "ideal_classical_circuit",
    "polynomial_values",
    "random_density_matrices",
    "rz_unitary",
    "simulate_weak_upload_circuit",
    "swap_test_purity",
    "trace_norm",
    "weak_upload_bound",
    "weak_upload_error_curve",
]
