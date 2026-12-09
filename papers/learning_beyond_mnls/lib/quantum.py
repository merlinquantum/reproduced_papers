"""Exact simulation of the paper's quantum Fourier models (signal models S2-S4).

Conventions (fixed here; deviations from the paper are listed in the README):

* Qubit k is bit ``n - 1 - k`` of the basis index (qubit 0 is the most
  significant bit), so ``Z_0 = Z (x) I (x) ... (x) I``.
* A Hamiltonian encoding is ``S(x) = exp(-i x H)`` with H diagonal; we store the
  eigenvalues ``lambda_j`` of H. For a state rho0 before the encoding and an
  observable A after it, S rho0 S^dag has entries rho0_jk e^{i x (lambda_k - lambda_j)}, so

      f(x) = Tr(A S(x) rho0 S(x)^dag) = sum_{j,k} A_kj rho0_jk e^{i x (lambda_k - lambda_j)}

  and the coefficient of e^{i omega x} is c_omega = sum_{lambda_k - lambda_j = omega} A_kj rho0_jk.
* Ternary encoding (paper Eq. 17): H = sum_k 3^k Z_k / 2. Eigenvalue
  differences are the integers sum_k 3^k t_k, t_k in {-1, 0, 1}, so the spectrum
  is every integer in [-(3^n - 1)/2, (3^n - 1)/2] with multiplicity
  2^(n - t(omega)). The paper writes RZ_k(x 3^k / 2); with RZ(theta) =
  exp(-i theta Z / 2) that would give half-integer differences, so we use the
  generator that reproduces the stated integer spectrum.
* Pauli encoding: H = sum_k Z_k / 2, spectrum {-n, ..., n}, binomial
  multiplicities.
* Golomb encoding: H = diag(g_0, ..., g_{N-1}) for a Golomb ruler g, so every
  nonzero difference occurs once. The paper writes exp(-i x R_G / 2); dropping
  the 1/2 keeps the frequencies integer and only relabels them.
"""

from __future__ import annotations

import itertools
from functools import reduce

import numpy as np

PAULI = {
    "I": np.eye(2, dtype=np.complex128),
    "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
}

# Optimal Golomb rulers (OGR) with N marks, N = 2^n for n = 2, 3, 4.
OPTIMAL_GOLOMB_RULERS = {
    4: (0, 1, 4, 6),
    8: (0, 1, 4, 9, 15, 22, 32, 34),
    16: (0, 1, 4, 11, 26, 32, 56, 68, 76, 115, 117, 134, 150, 163, 168, 177),
}


def haar_unitary(rng: np.random.Generator, N: int) -> np.ndarray:
    """Draw an N x N Haar-random unitary.

    QR decomposition of a complex Ginibre matrix, with the phases of R's
    diagonal moved into Q so that the distribution is exactly Haar (Mezzadri 2007).
    """
    ginibre = (
        rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
    ) / np.sqrt(2.0)
    q, r = np.linalg.qr(ginibre)
    phases = np.diag(r) / np.abs(np.diag(r))
    return q * phases[None, :]


def pauli_on_qubit(n: int, qubit: int, which: str) -> np.ndarray:
    """Return the 2^n x 2^n matrix of a single-qubit Pauli on ``qubit`` (qubit 0 = MSB)."""
    if not 0 <= qubit < n:
        raise ValueError(f"qubit {qubit} out of range for n = {n}")
    factors = [PAULI[which] if k == qubit else PAULI["I"] for k in range(n)]
    return reduce(np.kron, factors)


def observable(n: int, name: str) -> np.ndarray:
    """Observable by name: ``"Z0"`` or ``"X0"`` (single-qubit Pauli on qubit 0)."""
    if len(name) != 2 or name[0] not in "XYZ" or not name[1].isdigit():
        raise ValueError(f"Unknown observable {name!r}; expected e.g. 'Z0' or 'X0'")
    return pauli_on_qubit(n, int(name[1]), name[0])


def z_values(n: int) -> np.ndarray:
    """Z eigenvalues of each qubit for each basis state, shape ``(2^n, n)``, entries +-1."""
    index = np.arange(2**n)
    bits = (index[:, None] >> (n - 1 - np.arange(n))[None, :]) & 1
    return 1 - 2 * bits


def erdos_turan_ruler(N: int) -> tuple[int, ...]:
    """Golomb ruler with N marks from the Erdos-Turan construction.

    For a prime q >= N the marks 2 q k + (k^2 mod q), k = 0..q-1, have distinct
    pairwise differences; any N of them form a Golomb ruler.
    """
    q = N
    while not _is_prime(q):
        q += 1
    return tuple(2 * q * k + (k * k) % q for k in range(N))


def golomb_ruler(N: int) -> tuple[int, ...]:
    """Golomb ruler with N marks: optimal for N in {4, 8, 16}, Erdos-Turan otherwise."""
    return OPTIMAL_GOLOMB_RULERS.get(N) or erdos_turan_ruler(N)


def is_golomb_ruler(marks) -> bool:
    """True when all pairwise differences of ``marks`` are distinct."""
    differences = [abs(b - a) for a, b in itertools.combinations(marks, 2)]
    return len(differences) == len(set(differences)) and 0 not in differences


def encoding_eigenvalues(encoding: str, n: int) -> np.ndarray:
    """Eigenvalues of the diagonal encoding generator H, shape ``(2^n,)``.

    Parameters
    ----------
    encoding : str
        ``"ternary"``, ``"pauli"`` or ``"golomb"`` (see module docstring).
    n : int
        Number of qubits.
    """
    if encoding == "ternary":
        return z_values(n) @ (3.0 ** np.arange(n)) / 2.0
    if encoding == "pauli":
        return z_values(n).sum(axis=1) / 2.0
    if encoding == "golomb":
        return np.array(golomb_ruler(2**n), dtype=np.float64)
    raise ValueError(f"Unknown encoding {encoding!r}")


def _integer_differences(eigenvalues: np.ndarray) -> np.ndarray:
    """Matrix D_jk = lambda_k - lambda_j as integers (fails if not integer)."""
    differences = eigenvalues[None, :] - eigenvalues[:, None]
    rounded = np.rint(differences)
    if np.max(np.abs(differences - rounded)) > 1e-9:
        raise ValueError("Encoding spectrum is not integer")
    return rounded.astype(np.int64)


def spectrum_multiplicity(eigenvalues: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(frequencies, multiplicity)`` over the integer range [-W, W].

    ``multiplicity[i]`` counts the pairs (j, k) with lambda_k - lambda_j =
    frequencies[i] (the paper's |R(omega)|).
    """
    differences = _integer_differences(eigenvalues)
    width = int(np.max(np.abs(differences)))
    counts = np.bincount((differences + width).ravel(), minlength=2 * width + 1)
    return np.arange(-width, width + 1), counts


def fourier_coefficients(
    A: np.ndarray, rho0: np.ndarray, eigenvalues: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Fourier coefficients of f(x) = Tr(A S(x) rho0 S(x)^dag).

    Parameters
    ----------
    A : numpy.ndarray
        Observable after the encoding (e.g. V^dag O V), shape ``(N, N)``.
    rho0 : numpy.ndarray
        State before the encoding, shape ``(N, N)``.
    eigenvalues : numpy.ndarray
        Integer-spaced eigenvalues of the encoding generator, shape ``(N,)``.

    Returns
    -------
    tuple of numpy.ndarray
        ``frequencies`` (integers -W..W) and complex ``coefficients`` c_omega with
        f(x) = sum_omega c_omega e^{i omega x}.
    """
    differences = _integer_differences(eigenvalues)
    width = int(np.max(np.abs(differences)))
    # c_omega = sum over (j, k) with lambda_k - lambda_j = omega of A_kj rho0_jk.
    weights = (A.T * rho0).ravel()
    index = (differences + width).ravel()
    real = np.bincount(index, weights=weights.real, minlength=2 * width + 1)
    imag = np.bincount(index, weights=weights.imag, minlength=2 * width + 1)
    return np.arange(-width, width + 1), real + 1j * imag


def plus_state_density(N: int) -> np.ndarray:
    """|+><+|^n as a dense matrix."""
    return np.full((N, N), 1.0 / N, dtype=np.complex128)


def simple_model_coefficients(V: np.ndarray, O: np.ndarray, eigenvalues: np.ndarray):  # noqa: E741
    """Coefficients of the simple quantum Fourier model (paper Eq. 17).

    f_Q(x) = Tr(O V S(x) |+><+| S(x)^dag V^dag).
    """
    A = V.conj().T @ O @ V
    return fourier_coefficients(A, plus_state_density(V.shape[0]), eigenvalues)


def reuploading_coefficients(
    V1: np.ndarray,
    V2: np.ndarray,
    O: np.ndarray,  # noqa: E741
    eigenvalues: np.ndarray,
):
    """Coefficients of the single-layer re-uploading model (paper Eq. 18).

    f(x) = <0| V1^dag S(x)^dag V2^dag O V2 S(x) V1 |0>.
    """
    psi0 = V1[:, 0]
    rho0 = np.outer(psi0, psi0.conj())
    A = V2.conj().T @ O @ V2
    return fourier_coefficients(A, rho0, eigenvalues)


def evaluate_circuit(
    x: np.ndarray,
    psi0: np.ndarray,
    eigenvalues: np.ndarray,
    V_after: np.ndarray,
    O: np.ndarray,  # noqa: E741
) -> np.ndarray:
    """Directly simulate f(x) = <psi(x)| V^dag O V |psi(x)>, psi(x) = S(x) psi0.

    Independent of the coefficient grouping; used to test it.
    """
    x = np.atleast_1d(x)
    states = np.exp(-1j * np.outer(x, eigenvalues)) * psi0[None, :]
    rotated = states @ V_after.T
    return np.real(np.einsum("bi,ij,bj->b", rotated.conj(), O, rotated))


def evaluate_fourier_series(
    frequencies: np.ndarray, coefficients: np.ndarray, x: np.ndarray
) -> np.ndarray:
    """Evaluate Re sum_omega c_omega e^{i omega x} at scalar inputs x."""
    x = np.atleast_1d(x)
    return np.real(np.exp(1j * np.outer(x, frequencies)) @ coefficients)


def norm_summary(
    frequencies: np.ndarray, coefficients: np.ndarray, multiplicity: np.ndarray
) -> dict:
    """Weight norms of a scalar Fourier model under the candidate p countings.

    The paper's Thms. 4, 10, 11 state E||beta_Q||^2 = p/(N+1) but count p
    differently for the two encodings. We report:

    * ``norm_sq_complex``: complex basis phi_omega = p^-1/2 e^{i omega x} over the
      full spectrum (negative, zero and positive frequencies with multiplicity
      > 0), p = ``spectrum_size_full``: ||beta||^2 = p sum_omega |c_omega|^2.
    * ``norm_sq_real_p_pos``: real basis p^-1/2 [1, cos, sin] (Eq. 15 plus the
      constant), p = number of positive frequencies: ||beta||^2 =
      p (4 sum_{omega>0} |c_omega|^2 + c_0^2) = p (2 E[f^2] - E[f]^2) (Prop. 1).
    * ``norm_sq_real_p_feat``: same basis with p = 2 x positive frequencies.
    * ``var_x``: Var_x f = 2 sum_{omega>0} |c_omega|^2 for uniform x.
    """
    in_spectrum = multiplicity > 0
    abs_sq = np.abs(coefficients) ** 2
    positive = (frequencies > 0) & in_spectrum
    zero = frequencies == 0
    sum_sq_all = float(abs_sq[in_spectrum].sum())
    sum_sq_positive = float(abs_sq[positive].sum())
    c0 = complex(coefficients[zero][0]) if zero.any() else 0.0j
    n_full = int(in_spectrum.sum())
    n_positive = int(positive.sum())
    real_core = 4.0 * sum_sq_positive + abs(c0) ** 2
    return {
        "spectrum_size_full": n_full,
        "spectrum_size_positive": n_positive,
        "sum_sq_all": sum_sq_all,
        "sum_sq_positive": sum_sq_positive,
        "c0_real": float(c0.real),
        "c0_imag": float(c0.imag),
        "norm_sq_complex": n_full * sum_sq_all,
        "norm_sq_real_p_pos": n_positive * real_core,
        "norm_sq_real_p_feat": 2 * n_positive * real_core,
        "var_x": 2.0 * sum_sq_positive,
        "mean_sq_x": sum_sq_all,
    }


def real_feature_weights(
    frequencies: np.ndarray,
    coefficients: np.ndarray,
    omegas: np.ndarray,
    include_constant: bool,
) -> np.ndarray:
    """Express a scalar Fourier model in the S1 feature basis (lib/data.py).

    With phi = p^-1/2 [1?, cos(omega x), sin(omega x)] over ``omegas`` (d = 1),
    c e^{i w x} + conj(c) e^{-i w x} = 2 Re(c) cos(w x) - 2 Im(c) sin(w x), so
    beta_cos = sqrt(p) 2 Re c_w, beta_sin = -sqrt(p) 2 Im c_w, beta_0 = sqrt(p) c_0.

    Raises
    ------
    ValueError
        If the model has weight on a frequency outside ``omegas`` (the feature
        map would not represent it), or a nonzero constant without the constant
        feature.
    """
    if omegas.shape[1] != 1:
        raise ValueError("Scalar models need d = 1 frequencies")
    p = omegas.shape[0]
    lookup = {int(w): i for i, w in enumerate(frequencies)}
    represented = {int(w) for w in omegas[:, 0]} | {-int(w) for w in omegas[:, 0]} | {0}
    stray = [
        w
        for w, c in zip(frequencies, coefficients)
        if abs(c) > 1e-12 and int(w) not in represented
    ]
    if stray:
        raise ValueError(
            f"Model has weight on frequencies outside the feature map: {stray[:5]}"
        )
    c_pos = np.array(
        [
            coefficients[lookup[int(w)]] if int(w) in lookup else 0.0
            for w in omegas[:, 0]
        ]
    )
    c0 = coefficients[lookup[0]] if 0 in lookup else 0.0
    beta = [np.sqrt(p) * 2 * c_pos.real, -np.sqrt(p) * 2 * c_pos.imag]
    if include_constant:
        beta.insert(0, np.array([np.sqrt(p) * np.real(c0)]))
    elif abs(c0) > 1e-10:
        raise ValueError(
            f"Model has a constant term {c0} but the feature map has no constant feature"
        )
    return np.concatenate(beta)


# --------------------------------------------------------------------------
# Discrete logarithm model (paper Sec. IV E, App. I; signal model S4)
# --------------------------------------------------------------------------


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    divisor = 2
    while divisor * divisor <= value:
        if value % divisor == 0:
            return False
        divisor += 1
    return True


def largest_prime_at_most(N: int) -> int:
    """Largest prime q <= N."""
    for candidate in range(N, 1, -1):
        if _is_prime(candidate):
            return candidate
    raise ValueError(f"No prime <= {N}")


def is_primitive_root(g: int, q: int) -> bool:
    """True when g generates the multiplicative group Z_q^*."""
    return len({pow(g, k, q) for k in range(q - 1)}) == q - 1


def smallest_primitive_root(q: int) -> int:
    """Smallest primitive root modulo prime q."""
    for g in range(2, q):
        if is_primitive_root(g, q):
            return g
    if q == 2:
        return 1
    raise ValueError(f"No primitive root mod {q}")


def dlp_permutation(n: int) -> dict:
    """U_DLP : |i> -> |log_g(i) + 1> as a permutation of {0, ..., 2^n - 1}.

    The paper defines the map on Z_q^* only. Assumption (ours): q is the
    largest prime <= N = 2^n, g its smallest primitive root, and the map is the
    identity on indices outside [1, q - 1]. log_g(i) lies in [0, q - 2], so
    log_g(i) + 1 lies in [1, q - 1] and the map is a bijection.

    Returns
    -------
    dict
        ``perm`` (perm[i] = image of i), ``q``, ``g``.
    """
    N = 2**n
    q = largest_prime_at_most(N)
    g = smallest_primitive_root(q)
    discrete_log = {pow(g, k, q): k for k in range(q - 1)}
    perm = np.arange(N)
    for i in range(1, q):
        perm[i] = discrete_log[i] + 1
    return {"perm": perm, "q": q, "g": g}


def dlp_signs(perm: np.ndarray) -> np.ndarray:
    """b_y = (U^dag Z_0 U)_yy = (-1)^{b0(perm[y])}, b0 = the 0th (least significant) bit."""
    return 1 - 2 * (perm & 1)


def dlp_basis_functions(x: np.ndarray, n: int) -> np.ndarray:
    """phi_y(x) = 2^-n prod_i (1 + (-1)^{y_i} cos x_i), y_i = bit i of y (Eq. I6).

    Returns shape ``(len(x), 2^n)``.
    """
    y = np.arange(2**n)
    signs = 1 - 2 * ((y[:, None] >> np.arange(n)[None, :]) & 1)
    factors = 1.0 + signs[None, :, :] * np.cos(x)[:, None, :]
    return np.prod(factors, axis=2) / 2**n


def dlp_direct(x: np.ndarray, perm: np.ndarray, n: int) -> np.ndarray:
    """Directly simulate f_DLP(x) = Tr(U^dag Z_0 U |psi(x)><psi(x)|), |psi> = (x)_i RY(x_i)|0>.

    Qubit i carries bit i of the basis index here (the paper's b0 is bit 0).
    Amplitude of y: prod_i cos(x_i/2) if y_i = 0 else sin(x_i/2).
    """
    y = np.arange(2**n)
    bits = (y[:, None] >> np.arange(n)[None, :]) & 1
    half = x[:, None, :] / 2.0
    amplitudes = np.prod(
        np.where(bits[None, :, :] == 0, np.cos(half), np.sin(half)), axis=2
    )
    permuted = np.zeros_like(amplitudes)
    permuted[:, perm] = amplitudes
    z0 = 1 - 2 * (y & 1)
    return (permuted**2) @ z0


def dlp_cosine_coefficients(signs: np.ndarray, n: int) -> np.ndarray:
    """Coefficients a_T of f = sum_T a_T prod_{i in T} cos x_i, indexed by bitmask T.

    a_T = 2^-n sum_y b_y prod_{i in T} (-1)^{y_i} (a Walsh-Hadamard transform).
    """
    a = signs.astype(np.float64).copy()
    h = 1
    while h < a.size:
        for start in range(0, a.size, 2 * h):
            left = a[start : start + h].copy()
            right = a[start + h : start + 2 * h].copy()
            a[start : start + h] = left + right
            a[start + h : start + 2 * h] = left - right
        h *= 2
    return a / 2**n
