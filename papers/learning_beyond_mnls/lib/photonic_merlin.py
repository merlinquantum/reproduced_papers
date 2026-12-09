"""Photonic Fourier models in MerLin (Phase 4 adaptation; not part of the original reproduction).

Model (the photonic counterpart of the paper's re-uploading model, Eq. 18; Gan et al. 2022):

    f(x) = <psi_in| U1^dag S(x)^dag U2^dag O U2 S(x) U1 |psi_in>,

* ``m`` optical modes, ``n`` indistinguishable photons, input Fock state with one
  photon in each of modes 0..n-1;
* U1, U2 linear-optical interferometers (fixed Haar matrices on U(m), or
  trainable MZI meshes);
* S(x) phase shifters: mode k gets phase w_k x, so a Fock state |s> picks up
  exp(i x lambda(s)) with lambda(s) = sum_k w_k s_k;
* O diagonal in the Fock basis, read with photon-number-resolving detectors
  (MerLin ``ComputationSpace.FOCK``), |f| <= 1 like the Pauli Z0 of the qubit
  models. Two readouts (``READOUTS``):

  - ``"parity_n0"``: O = (-1)^{n_0}, the photon-number parity of mode 0, computed
    from the Fock outcome probabilities. It is nonlinear in n_0, so multiphoton
    interference enters f and its spectrum is the full {lambda(s) - lambda(t)}
    (Amendment 2026-12-08T19:36Z, LOG.md).
  - ``"mean_n0"``: O = (2 n_0 - n) / n, the readout of the first P5/P11 runs. For a
    Fock input <n_0> = sum_i s_i |V_0i|^2, so f is single-photon interference: its
    spectrum is only {w_k - w_l} and f <= 2/n - 1 (LOG.md, "Root cause"). Kept to
    reproduce those runs.

The encoding eigenvalues lambda(s) are integers, so f is a Fourier series on
the integer spectrum {lambda(s) - lambda(t)} inside [-W, W], W = max lambda.
Its exact coefficients follow from 2W + 1 equispaced evaluations (a DFT).

Fock basis convention in this module: all occupation tuples of n photons in m
modes, in ``itertools.product`` order. MerLin's outcome order is never assumed:
``parity_n0`` reads each outcome's occupation from ``layer.output_keys``.
"""

from __future__ import annotations

import itertools
import math

import merlin as ml
import numpy as np
import perceval as pcvl
import torch

from . import quantum

ENCODINGS = ("photon_number", "exponential", "golomb")
READOUTS = ("parity_n0", "mean_n0")


def fock_basis(n_photons: int, n_modes: int) -> list[tuple[int, ...]]:
    """All occupation tuples with ``n_photons`` photons in ``n_modes`` modes.

    Lexicographic order (the order of filtering ``itertools.product``, used by the
    P5 run), built from the C(m + n - 1, n) multisets so that many modes stay cheap.
    """
    basis = []
    for modes in itertools.combinations_with_replacement(range(n_modes), n_photons):
        occupation = [0] * n_modes
        for mode in modes:
            occupation[mode] += 1
        basis.append(tuple(occupation))
    return sorted(basis)


def input_state(n_photons: int, n_modes: int) -> list[int]:
    """One photon in each of modes 0..n-1 (mode 0 carries the encoding and the readout).

    Raises
    ------
    ValueError
        If there are more photons than modes.
    """
    if n_photons > n_modes:
        raise ValueError(f"n_photons={n_photons} > n_modes={n_modes}")
    return [1] * n_photons + [0] * (n_modes - n_photons)


def encoding_weights(encoding: str, n_photons: int, n_modes: int) -> np.ndarray:
    """Phase-shifter weights w_k (mode k gets phase w_k x).

    * ``photon_number``: w = [1] on mode 0; spectrum {-n, ..., n} (Pauli analogue).
    * ``exponential``: w_k = (n + 1)^k on modes 0..m-2 (ternary analogue). The
      occupations on those modes are base-(n+1) digits, so lambda(s) is distinct
      for distinct Fock states and W = n (n + 1)^(m - 2).
    * ``golomb``: w_k = mark k of a Golomb ruler with m marks on all m modes (the
      paper's Golomb encoding, ``quantum.golomb_ruler``). A Golomb ruler is a Sidon
      set (pairwise sums distinct), so for n = 2 every Fock state has its own
      eigenvalue, while W grows only like m^2 (Amendment 2026-12-08T16:10Z, LOG.md).
    """
    if encoding == "photon_number":
        return np.array([1], dtype=np.int64)
    if encoding == "exponential":
        if n_modes < 2:
            raise ValueError("exponential encoding needs at least 2 modes")
        return (n_photons + 1) ** np.arange(n_modes - 1, dtype=np.int64)
    if encoding == "golomb":
        return np.array(quantum.golomb_ruler(n_modes), dtype=np.int64)
    raise ValueError(f"Unknown photonic encoding {encoding!r}; choose from {ENCODINGS}")


def encoding_eigenvalues(encoding: str, n_photons: int, n_modes: int) -> np.ndarray:
    """lambda(s) = sum_k w_k s_k over ``fock_basis`` (integers)."""
    weights = encoding_weights(encoding, n_photons, n_modes)
    basis = np.array(fock_basis(n_photons, n_modes))
    return basis[:, : weights.size] @ weights


def occupation_observable(readout: str, n0: np.ndarray, n_photons: int) -> np.ndarray:
    """O as a function of the mode-0 occupation n_0 (see ``READOUTS``)."""
    n0 = np.asarray(n0, dtype=np.float64)
    if readout == "parity_n0":
        return (-1.0) ** n0
    if readout == "mean_n0":
        return (2.0 * n0 - n_photons) / n_photons
    raise ValueError(f"Unknown readout {readout!r}; choose from {READOUTS}")


def observable_diagonal(n_photons: int, n_modes: int, readout: str) -> np.ndarray:
    """Diagonal of O in ``fock_basis``."""
    basis = np.array(fock_basis(n_photons, n_modes))
    return occupation_observable(readout, basis[:, 0], n_photons)


def _permanent(matrix: np.ndarray) -> complex:
    """Permanent by the Ryser formula (exact; n <= 6 here)."""
    size = matrix.shape[0]
    if size == 0:
        return 1.0 + 0.0j
    total = 0.0j
    for subset_size in range(1, size + 1):
        for columns in itertools.combinations(range(size), subset_size):
            row_sums = matrix[:, columns].sum(axis=1)
            total += (-1) ** subset_size * np.prod(row_sums)
    return (-1) ** size * total


def fock_unitary(U: np.ndarray, n_photons: int) -> np.ndarray:
    """Action of the mode unitary U on the n-photon Fock space (independent reference).

    <t| Phi(U) |s> = Perm(U[t-rows, s-columns]) / sqrt(prod_i t_i! prod_j s_j!),
    with a_j^dag -> sum_i U_ij a_i^dag. Used by the tests and as a per-group
    cross-check of the MerLin simulation.
    """
    basis = fock_basis(n_photons, U.shape[0])
    result = np.zeros((len(basis), len(basis)), dtype=np.complex128)
    for col, s in enumerate(basis):
        cols = [mode for mode, count in enumerate(s) for _ in range(count)]
        norm_s = math.prod(math.factorial(c) for c in s)
        for row, t in enumerate(basis):
            rows = [mode for mode, count in enumerate(t) for _ in range(count)]
            norm_t = math.prod(math.factorial(c) for c in t)
            result[row, col] = _permanent(U[np.ix_(rows, cols)]) / math.sqrt(
                norm_s * norm_t
            )
    return result


def reference_coefficients(
    psi0: np.ndarray,
    V_after: np.ndarray,
    encoding: str,
    n_photons: int,
    n_modes: int,
    readout: str,
):
    """Exact coefficients of f(x) = <psi0| S^dag V^dag O V S |psi0> on the Fock space.

    ``psi0`` is the state just before the encoding (Phi(U1) psi_in for linear
    optics, a Haar state for the U(N) control) and ``V_after`` the N x N unitary
    after it. ``quantum.fourier_coefficients`` uses S = exp(-i x H), so H = -Lambda
    gives the photonic S = exp(+i x Lambda).
    """
    O = np.diag(observable_diagonal(n_photons, n_modes, readout)).astype(  # noqa: E741
        np.complex128
    )
    A = V_after.conj().T @ O @ V_after
    rho0 = np.outer(psi0, psi0.conj())
    eigenvalues = -encoding_eigenvalues(encoding, n_photons, n_modes).astype(float)
    return quantum.fourier_coefficients(A, rho0, eigenvalues)


def spectrum_width(encoding: str, n_photons: int, n_modes: int) -> int:
    """W = max lambda - min lambda: the largest frequency of the model."""
    eigenvalues = encoding_eigenvalues(encoding, n_photons, n_modes)
    return int(eigenvalues.max() - eigenvalues.min())


def dft_coefficients(values: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact Fourier coefficients from f at x_j = 2 pi j / K, K = 2W + 1.

    Returns ``(frequencies -W..W, c_omega)`` with f(x) = sum c_omega e^{i omega x}.
    """
    K = 2 * width + 1
    if values.shape[-1] != K:
        raise ValueError(f"Expected {K} samples, got {values.shape[-1]}")
    spectrum = np.fft.fft(values) / K
    frequencies = np.arange(-width, width + 1)
    return frequencies, spectrum[frequencies % K]


def dft_grid(width: int) -> np.ndarray:
    """The K = 2W + 1 equispaced inputs used by ``dft_coefficients``."""
    K = 2 * width + 1
    return 2 * np.pi * np.arange(K) / K


def _encoding_circuit(n_modes: int, weights: np.ndarray) -> pcvl.Circuit:
    circuit = pcvl.Circuit(n_modes)
    for mode in range(weights.size):
        circuit.add(mode, pcvl.PS(pcvl.P(f"px{mode}")))
    return circuit


def _mzi_mesh(n_modes: int, prefix: str) -> pcvl.Circuit:
    """Trainable rectangular MZI mesh (universal on U(m)); m (m - 1) phases."""
    return pcvl.GenericInterferometer(
        n_modes,
        lambda i: (
            pcvl.BS()
            // pcvl.PS(pcvl.P(f"theta_{prefix}{i}_a"))
            // pcvl.BS()
            // pcvl.PS(pcvl.P(f"theta_{prefix}{i}_b"))
        ),
        shape=pcvl.InterferometerShape.RECTANGLE,
    )


class PhotonicFourierModel(torch.nn.Module):
    """MerLin photonic Fourier model with a PNR readout of mode 0.

    Parameters
    ----------
    encoding : str
        One of ``ENCODINGS`` (see ``encoding_weights``).
    n_photons, n_modes : int
        Photon and mode numbers.
    readout : str
        One of ``READOUTS``: ``"parity_n0"`` (Fock outcome probabilities, multiphoton)
        or ``"mean_n0"`` (mode expectations, single-photon interference).
    U1, U2 : numpy.ndarray | None
        Fixed m x m interferometers (Haar draws). If both are None, the
        interferometers are trainable MZI meshes. Default value is None.
    init : str | None
        For trainable meshes: ``"small"`` (phases ~ N(0, init_scale^2)) or
        ``"uniform"`` (phases ~ U[0, 2 pi)). Default value is None.
    init_scale : float
        Standard deviation for ``"small"``. Default value is 0.1.
    generator : torch.Generator | None
        Seeded generator for the initial phases. Default value is None.
    """

    def __init__(
        self,
        encoding,
        n_photons,
        n_modes,
        readout,
        U1=None,
        U2=None,
        init=None,
        init_scale=0.1,
        generator=None,
    ):
        super().__init__()
        self.encoding = encoding
        self.n_photons = n_photons
        self.n_modes = n_modes
        if readout not in READOUTS:
            raise ValueError(f"Unknown readout {readout!r}; choose from {READOUTS}")
        self.readout = readout
        self.width = spectrum_width(encoding, n_photons, n_modes)
        weights = encoding_weights(encoding, n_photons, n_modes)
        self.register_buffer("weights", torch.as_tensor(weights, dtype=torch.float64))
        trainable = U1 is None and U2 is None
        if not trainable and (U1 is None or U2 is None):
            raise ValueError("Give both U1 and U2, or neither for a trainable model")
        circuit = pcvl.Circuit(n_modes)
        if trainable:
            circuit.add(0, _mzi_mesh(n_modes, "l"), merge=True)
        else:
            circuit.add(0, pcvl.Unitary(pcvl.Matrix(U1)))
        circuit.add(0, _encoding_circuit(n_modes, weights), merge=True)
        if trainable:
            circuit.add(0, _mzi_mesh(n_modes, "r"), merge=True)
        else:
            circuit.add(0, pcvl.Unitary(pcvl.Matrix(U2)))
        self.layer = ml.QuantumLayer(
            input_size=weights.size,
            circuit=circuit,
            trainable_parameters=["theta"] if trainable else [],
            input_parameters=["px"],
            input_state=input_state(n_photons, n_modes),
            measurement_strategy=(
                ml.MeasurementStrategy.probs(computation_space=ml.ComputationSpace.FOCK)
                if readout == "parity_n0"
                else ml.MeasurementStrategy.mode_expectations(
                    computation_space=ml.ComputationSpace.FOCK
                )
            ),
            dtype=torch.float64,
        )
        if readout == "parity_n0":
            # O per detected outcome, matched by occupation, never by position.
            outcome_n0 = [tuple(key)[0] for key in self.layer.output_keys]
            if len(outcome_n0) != math.comb(n_modes + n_photons - 1, n_photons):
                raise RuntimeError("FOCK probs do not cover the n-photon Fock space")
            self.register_buffer(
                "outcome_observable",
                torch.as_tensor(
                    occupation_observable(readout, outcome_n0, n_photons),
                    dtype=torch.float64,
                ),
            )
        if trainable:
            self._initialise(init, init_scale, generator)

    def _initialise(self, init, init_scale, generator):
        with torch.no_grad():
            for parameter in self.layer.parameters():
                if init == "small":
                    values = (
                        torch.randn(
                            parameter.shape, generator=generator, dtype=torch.float64
                        )
                        * init_scale
                    )
                elif init == "uniform":
                    values = (
                        torch.rand(
                            parameter.shape, generator=generator, dtype=torch.float64
                        )
                        * 2
                        * math.pi
                    )
                else:
                    raise ValueError(f"Unknown init {init!r}")
                parameter.copy_(values.to(parameter.dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """f(x) for scalar inputs of shape ``(B,)`` or ``(B, 1)``."""
        x = x.reshape(-1).to(torch.float64)
        output = self.layer(x[:, None] * self.weights[None, :])
        if self.readout == "parity_n0":
            return output @ self.outcome_observable
        return (2.0 * output[:, 0] - self.n_photons) / self.n_photons

    def fourier_coefficients(self) -> tuple[np.ndarray, np.ndarray]:
        """Exact coefficients (DFT on 2W + 1 points), detached numpy."""
        with torch.no_grad():
            values = self(torch.as_tensor(dft_grid(self.width))).cpu().numpy()
        return dft_coefficients(values, self.width)

    def n_parameters(self) -> int:
        """Number of trainable phases."""
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))
