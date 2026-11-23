"""Density-matrix primitives for quantum data re-uploading.

The model keeps a single signal qubit ``A`` and repeatedly lets it interact with
a fresh copy of an input state ``rho`` held in register ``B`` (Cha, Park and
Lee, arXiv:2509.18530, Sec. 3). The input copy is traced out after every layer,
so each layer is a CPTP map on the signal qubit alone (Eq. 15).

Conventions
-----------
* Joint states are ordered signal first, input second: the joint basis index is
  ``2 * a + b`` for the signal bit ``a`` and the input basis index ``b``.
* Every tensor carries a leading batch dimension ``N``.
* Real tensors use ``float32`` or ``float64``; complex tensors use the matching
  ``complex64`` or ``complex128``.
"""

from __future__ import annotations

import torch

_COMPLEX_FOR_REAL = {
    torch.float32: torch.complex64,
    torch.float64: torch.complex128,
}


def complex_dtype_for(real_dtype: torch.dtype) -> torch.dtype:
    """Return the complex dtype that pairs with a real dtype.

    Parameters
    ----------
    real_dtype : torch.dtype
        ``torch.float32`` or ``torch.float64``.

    Returns
    -------
    torch.dtype
        ``torch.complex64`` or ``torch.complex128``.

    Raises
    ------
    ValueError
        If ``real_dtype`` is not ``float32`` or ``float64``.
    """
    if real_dtype not in _COMPLEX_FOR_REAL:
        raise ValueError(
            f"Quantum simulation supports float32 and float64, got {real_dtype}."
        )
    return _COMPLEX_FOR_REAL[real_dtype]


def pauli_matrices(
    real_dtype: torch.dtype, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the identity and the Pauli X, Y, Z matrices.

    Parameters
    ----------
    real_dtype : torch.dtype
        Real dtype that selects the complex precision.
    device : torch.device | str
        Device of the returned tensors.

    Returns
    -------
    tuple of torch.Tensor
        ``(identity, sigma_x, sigma_y, sigma_z)``, each of shape ``(2, 2)``.
    """
    complex_dtype = complex_dtype_for(real_dtype)
    kwargs = {"dtype": complex_dtype, "device": device}
    identity = torch.eye(2, **kwargs)
    sigma_x = torch.tensor([[0, 1], [1, 0]], **kwargs)
    sigma_y = torch.tensor([[0, -1j], [1j, 0]], **kwargs)
    sigma_z = torch.tensor([[1, 0], [0, -1]], **kwargs)
    return identity, sigma_x, sigma_y, sigma_z


def signal_state_density(
    name: str, batch_size: int, real_dtype: torch.dtype, device: torch.device | str
) -> torch.Tensor:
    """Return the initial signal-qubit density matrix, repeated over a batch.

    Parameters
    ----------
    name : str
        ``"zero"`` for ``|0><0|`` or ``"plus"`` for ``|+><+|``. The paper uses
        ``|+>`` in Sec. 3.1 and ``|0>`` in Theorem 2 and Sec. 5, so both are
        selectable.
    batch_size : int
        Number of copies.
    real_dtype : torch.dtype
        Real dtype that selects the complex precision.
    device : torch.device | str
        Device of the returned tensor.

    Returns
    -------
    torch.Tensor
        Density matrices of shape ``(batch_size, 2, 2)``.

    Raises
    ------
    ValueError
        If ``name`` is not ``"zero"`` or ``"plus"``.
    """
    complex_dtype = complex_dtype_for(real_dtype)
    if name == "zero":
        ket = torch.tensor([1.0, 0.0], dtype=complex_dtype, device=device)
    elif name == "plus":
        ket = torch.tensor([1.0, 1.0], dtype=complex_dtype, device=device) / 2**0.5
    else:
        raise ValueError(f"initial_state must be 'zero' or 'plus', got {name!r}.")
    density = torch.outer(ket, ket.conj())
    return density.unsqueeze(0).repeat(batch_size, 1, 1)


def density_from_bloch(bloch: torch.Tensor) -> torch.Tensor:
    """Build single-qubit density matrices ``(I + r . sigma) / 2``.

    Parameters
    ----------
    bloch : torch.Tensor
        Bloch vectors of shape ``(N, 3)`` and real dtype.

    Returns
    -------
    torch.Tensor
        Density matrices of shape ``(N, 2, 2)``.
    """
    identity, sigma_x, sigma_y, sigma_z = pauli_matrices(bloch.dtype, bloch.device)
    components = bloch.to(complex_dtype_for(bloch.dtype))
    return 0.5 * (
        identity
        + components[:, 0, None, None] * sigma_x
        + components[:, 1, None, None] * sigma_y
        + components[:, 2, None, None] * sigma_z
    )


def single_parameter_input_density(lambdas: torch.Tensor) -> torch.Tensor:
    """Build the one-parameter input family of Sec. 3.1, Eq. (1).

    The pure state ``t|0> + sqrt(1 - t^2)|1>`` has ``lambda = 2 t^2 - 1`` and
    Bloch vector ``(sqrt(1 - lambda^2), 0, lambda)``.

    Parameters
    ----------
    lambdas : torch.Tensor
        Values of ``lambda`` in ``[-1, 1]`` with shape ``(N,)``.

    Returns
    -------
    torch.Tensor
        Density matrices of shape ``(N, 2, 2)``.
    """
    x_component = torch.sqrt(torch.clamp(1.0 - lambdas**2, min=0.0))
    bloch = torch.stack([x_component, torch.zeros_like(lambdas), lambdas], dim=-1)
    return density_from_bloch(bloch)


def density_from_statevectors(statevectors: torch.Tensor) -> torch.Tensor:
    """Return ``|psi><psi|`` for a batch of statevectors.

    Parameters
    ----------
    statevectors : torch.Tensor
        Complex statevectors of shape ``(N, d)``.

    Returns
    -------
    torch.Tensor
        Density matrices of shape ``(N, d, d)``.
    """
    return statevectors[:, :, None] * statevectors[:, None, :].conj()


def batched_kron(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Kronecker product of two batches of square matrices.

    Parameters
    ----------
    left : torch.Tensor
        Matrices of shape ``(N, a, a)``.
    right : torch.Tensor
        Matrices of shape ``(N, b, b)``.

    Returns
    -------
    torch.Tensor
        ``left (x) right`` of shape ``(N, a * b, a * b)``.
    """
    batch, dim_left, _ = left.shape
    dim_right = right.shape[-1]
    product = torch.einsum("nij,nkl->nikjl", left, right)
    return product.reshape(batch, dim_left * dim_right, dim_left * dim_right)


def partial_trace_second(
    joint: torch.Tensor, dim_first: int, dim_second: int
) -> torch.Tensor:
    """Trace out the second subsystem of a bipartite density matrix.

    Parameters
    ----------
    joint : torch.Tensor
        Density matrices of shape ``(N, dim_first * dim_second, ...)``.
    dim_first : int
        Dimension of the retained subsystem.
    dim_second : int
        Dimension of the traced-out subsystem.

    Returns
    -------
    torch.Tensor
        Reduced density matrices of shape ``(N, dim_first, dim_first)``.
    """
    reshaped = joint.reshape(
        joint.shape[0], dim_first, dim_second, dim_first, dim_second
    )
    return torch.einsum("nikjk->nij", reshaped)


def reupload_layer(
    signal: torch.Tensor, input_state: torch.Tensor, unitary: torch.Tensor
) -> torch.Tensor:
    """Apply one re-uploading layer: interact, then discard the input copy.

    Implements ``Phi(tau) = tr_B[U (tau (x) rho) U^dagger]`` (Eq. 15), with the
    input copy ``rho`` freshly supplied at every layer.

    Parameters
    ----------
    signal : torch.Tensor
        Signal-qubit states of shape ``(N, 2, 2)``.
    input_state : torch.Tensor
        Input density matrices of shape ``(N, d, d)``.
    unitary : torch.Tensor
        Joint unitary on signal and input, shape ``(2 d, 2 d)``.

    Returns
    -------
    torch.Tensor
        Updated signal states of shape ``(N, 2, 2)``.
    """
    joint = batched_kron(signal, input_state)
    joint = unitary @ joint @ unitary.conj().T
    return partial_trace_second(joint, dim_first=2, dim_second=input_state.shape[-1])


def cnot_input_controls_signal(
    real_dtype: torch.dtype, device: torch.device | str
) -> torch.Tensor:
    """Return CNOT with the input qubit as control and the signal as target.

    In the signal-first basis ``|a b>`` the gate maps ``|a b>`` to
    ``|a xor b, b>`` (the CNOT of Fig. 3).

    Parameters
    ----------
    real_dtype : torch.dtype
        Real dtype that selects the complex precision.
    device : torch.device | str
        Device of the returned tensor.

    Returns
    -------
    torch.Tensor
        Unitary of shape ``(4, 4)``.
    """
    return torch.tensor(
        [[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]],
        dtype=complex_dtype_for(real_dtype),
        device=device,
    )


def restricted_layer(
    signal: torch.Tensor, input_state: torch.Tensor, signal_unitary: torch.Tensor
) -> torch.Tensor:
    """Apply one restricted layer of Fig. 3: a signal gate, then a CNOT.

    Parameters
    ----------
    signal : torch.Tensor
        Signal-qubit states of shape ``(N, 2, 2)``.
    input_state : torch.Tensor
        Single-qubit input density matrices of shape ``(N, 2, 2)``.
    signal_unitary : torch.Tensor
        Single-qubit unitary on the signal, shape ``(2, 2)``.

    Returns
    -------
    torch.Tensor
        Updated signal states of shape ``(N, 2, 2)``.
    """
    rotated = signal_unitary @ signal @ signal_unitary.conj().T
    cnot = cnot_input_controls_signal(rotated.real.dtype, rotated.device)
    joint = batched_kron(rotated, input_state)
    joint = cnot @ joint @ cnot.conj().T
    return partial_trace_second(joint, dim_first=2, dim_second=2)


def bloch_vector(density: torch.Tensor) -> torch.Tensor:
    """Return the Bloch vector of single-qubit density matrices.

    Parameters
    ----------
    density : torch.Tensor
        Density matrices of shape ``(N, 2, 2)``.

    Returns
    -------
    torch.Tensor
        Real vectors ``(tr(rho X), tr(rho Y), tr(rho Z))`` of shape ``(N, 3)``.
    """
    _, sigma_x, sigma_y, sigma_z = pauli_matrices(density.real.dtype, density.device)
    return torch.stack(
        [
            torch.einsum("nij,ji->n", density, pauli).real
            for pauli in (sigma_x, sigma_y, sigma_z)
        ],
        dim=-1,
    )


def reduced_state_first_qubit(statevectors: torch.Tensor) -> torch.Tensor:
    """Trace out the second qubit of two-qubit pure states.

    Parameters
    ----------
    statevectors : torch.Tensor
        Complex statevectors of shape ``(N, 4)`` in the basis ``|q1 q2>``.

    Returns
    -------
    torch.Tensor
        Reduced states of the first qubit, shape ``(N, 2, 2)``.
    """
    coefficients = statevectors.reshape(statevectors.shape[0], 2, 2)
    return torch.einsum("naj,nbj->nab", coefficients, coefficients.conj())


def purity(density: torch.Tensor) -> torch.Tensor:
    """Return ``tr(rho^2)`` for a batch of density matrices.

    Parameters
    ----------
    density : torch.Tensor
        Density matrices of shape ``(N, d, d)``.

    Returns
    -------
    torch.Tensor
        Purities of shape ``(N,)``.
    """
    return torch.einsum("nij,nji->n", density, density).real
