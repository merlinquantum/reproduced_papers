"""Tests of the Phase 4 MerLin photonic Fourier model (lib/photonic_merlin.py, lib/photonic_experiments.py)."""

from __future__ import annotations

import math

import common  # noqa: F401  (puts the repository on sys.path)
import numpy as np
import pytest
import torch
from learning_beyond_mnls.lib import photonic_experiments, photonic_merlin, quantum


def _haar_pair(seed, m):
    rng = np.random.default_rng(seed)
    return quantum.haar_unitary(rng, m), quantum.haar_unitary(rng, m)


@pytest.mark.parametrize("n,m", [(2, 3), (3, 3), (2, 4)])
def test_fock_unitary_is_unitary_and_a_representation(n, m):
    U, V = _haar_pair(0, m)
    phi_u = photonic_merlin.fock_unitary(U, n)
    N = math.comb(m + n - 1, n)
    assert phi_u.shape == (N, N)
    assert np.allclose(phi_u.conj().T @ phi_u, np.eye(N), atol=1e-10)
    assert np.allclose(
        photonic_merlin.fock_unitary(U @ V, n),
        phi_u @ photonic_merlin.fock_unitary(V, n),
        atol=1e-10,
    )


@pytest.mark.parametrize("n,m", [(2, 3), (3, 4), (4, 5)])
def test_encoding_spectra(n, m):
    pn = photonic_merlin.encoding_eigenvalues("photon_number", n, m)
    assert set(pn) == set(range(n + 1))
    ex = photonic_merlin.encoding_eigenvalues("exponential", n, m)
    assert len(set(ex)) == len(ex)  # distinct: base-(n+1) digits
    assert photonic_merlin.spectrum_width("exponential", n, m) == n * (n + 1) ** (m - 2)
    for encoding in photonic_merlin.ENCODINGS:
        _, multiplicity, omegas = photonic_experiments.photonic_spectrum(encoding, n, m)
        width = photonic_merlin.spectrum_width(encoding, n, m)
        assert omegas[-1, 0] == width and omegas[0, 0] >= 1
        assert omegas.shape[0] == int((multiplicity[width + 1 :] > 0).sum())
    # Contiguous cases (exponential has gaps from m = 4 on, e.g. 2 photons in 4 modes).
    _, _, pn = photonic_experiments.photonic_spectrum("photon_number", n, m)
    assert pn[:, 0].tolist() == list(range(1, n + 1))


@pytest.mark.parametrize("n,m", [(2, 3), (3, 4), (2, 6)])
def test_fock_basis_order_matches_product_enumeration(n, m):
    """P5 ran with the product-filter enumeration; the fast one must give the same order."""
    import itertools

    reference = [s for s in itertools.product(range(n + 1), repeat=m) if sum(s) == n]
    assert photonic_merlin.fock_basis(n, m) == reference


@pytest.mark.parametrize("m", [5, 10, 30])
def test_golomb_encoding_gives_distinct_two_photon_eigenvalues(m):
    eigenvalues = photonic_merlin.encoding_eigenvalues("golomb", 2, m)
    assert eigenvalues.size == math.comb(m + 1, 2)
    assert len(set(eigenvalues.tolist())) == eigenvalues.size


def test_exponential_spectrum_gap_example():
    _, _, omegas = photonic_experiments.photonic_spectrum("exponential", 2, 4)
    assert omegas.shape[0] == 17 and omegas[-1, 0] == 18


def test_thm8_constant_valid_for_gapped_photonic_spectrum():
    """Regression: exponential (3, 4) made both default designs singular (P11 attempt 1)."""
    from learning_beyond_mnls.lib import experiments

    _, _, omegas = photonic_experiments.photonic_spectrum("exponential", 3, 4)
    info = experiments.thm8_constant(np.random.default_rng(0), omegas, True, 2)
    assert np.isfinite(info["c"]) and info["c"] == info["c_pivoted_grid"]


def test_explicit_omegas_reproduce_the_contiguous_generator():
    from learning_beyond_mnls.lib import data

    cfg = {"d": 1, "p": 5, "M": 4, "n_test": 10, "target": "dense"}
    for include_constant in (False, True):
        cfg["include_constant"] = include_constant
        a = data.generate_fourier_dataset(cfg, 3, ("t",))
        b = data.generate_fourier_dataset(
            {**cfg, "omegas": np.arange(1, 6)[:, None]}, 3, ("t",)
        )
        for key in ("Phi_train", "y_train", "Phi_test", "beta_star"):
            assert np.array_equal(a[key], b[key])


def test_observables_are_bounded_and_input_state():
    diag = photonic_merlin.observable_diagonal(3, 4, "mean_n0")
    assert diag.min() == -1.0 and diag.max() == 1.0
    parity = photonic_merlin.observable_diagonal(3, 4, "parity_n0")
    basis = np.array(photonic_merlin.fock_basis(3, 4))
    assert np.array_equal(parity, np.where(basis[:, 0] % 2 == 0, 1.0, -1.0))
    with pytest.raises(ValueError):
        photonic_merlin.observable_diagonal(3, 4, "threshold")
    with pytest.raises(ValueError):
        photonic_merlin.PhotonicFourierModel("exponential", 2, 3, "threshold")
    assert photonic_merlin.input_state(3, 4) == [1, 1, 1, 0]
    with pytest.raises(ValueError):
        photonic_merlin.input_state(5, 4)


@pytest.mark.parametrize("readout", photonic_merlin.READOUTS)
@pytest.mark.parametrize("encoding", photonic_merlin.ENCODINGS)
@pytest.mark.parametrize("n,m", [(2, 3), (3, 4)])
def test_merlin_matches_permanent_reference(encoding, n, m, readout):
    """MerLin FOCK/PNR simulation equals the independent permanent simulation.

    Bunched outcomes carry weight for Haar interferometers, so this also checks that
    the FOCK computation space (PNR detection) is the one actually used, and it fixes
    the phase-shifter sign convention. For ``parity_n0`` it also checks that each
    outcome probability is matched to its occupation through ``output_keys``.
    """
    U1, U2 = _haar_pair(1, m)
    model = photonic_merlin.PhotonicFourierModel(encoding, n, m, readout, U1=U1, U2=U2)
    basis = photonic_merlin.fock_basis(n, m)
    psi0 = photonic_merlin.fock_unitary(U1, n)[
        :, basis.index(tuple(photonic_merlin.input_state(n, m)))
    ]
    frequencies, reference = photonic_merlin.reference_coefficients(
        psi0, photonic_merlin.fock_unitary(U2, n), encoding, n, m, readout
    )
    x = np.random.default_rng(2).uniform(0, 2 * np.pi, 7)
    with torch.no_grad():
        values = model(torch.as_tensor(x)).numpy()
    expected = quantum.evaluate_fourier_series(frequencies, reference, x)
    assert np.allclose(values, expected, atol=1e-9)
    dft_frequencies, coefficients = model.fourier_coefficients()
    assert np.array_equal(dft_frequencies, frequencies)
    assert np.allclose(coefficients, reference, atol=1e-9)


def test_trainable_model_parameters_gradients_and_seeding():
    n, m = 2, 3

    def build(seed):
        return photonic_merlin.PhotonicFourierModel(
            "exponential",
            n,
            m,
            "parity_n0",
            init="uniform",
            generator=torch.Generator().manual_seed(seed),
        )

    model = build(5)
    assert model.n_parameters() == 2 * m * (m - 1)
    x = torch.linspace(0, 2 * math.pi, 9, dtype=torch.float64)
    out = model(x)
    assert out.shape == (9,) and out.dtype == torch.float64
    assert torch.all(out.abs() <= 1 + 1e-12)
    out.pow(2).sum().backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert grads and all(g is not None for g in grads)
    assert sum(float(g.abs().sum()) for g in grads) > 0
    with torch.no_grad():
        assert torch.allclose(build(5)(x), build(5)(x))
        assert not torch.allclose(build(5)(x), build(6)(x))


def test_trained_model_is_a_fourier_series_on_its_spectrum():
    model = photonic_merlin.PhotonicFourierModel(
        "photon_number",
        3,
        4,
        "parity_n0",
        init="small",
        generator=torch.Generator().manual_seed(0),
    )
    frequencies, coefficients = model.fourier_coefficients()
    x = np.random.default_rng(3).uniform(0, 2 * np.pi, 5)
    with torch.no_grad():
        values = model(torch.as_tensor(x)).numpy()
    assert np.allclose(
        quantum.evaluate_fourier_series(frequencies, coefficients, x),
        values,
        atol=1e-10,
    )
    # f is real: c_{-omega} = conj(c_omega).
    assert np.allclose(coefficients, coefficients[::-1].conj(), atol=1e-12)


@pytest.mark.parametrize("readout", photonic_merlin.READOUTS)
def test_two_design_prediction_matches_haar_unitary_monte_carlo(readout):
    n, m = 2, 3
    diag = photonic_merlin.observable_diagonal(n, m, readout)
    N = diag.size
    rng = np.random.default_rng(4)
    values = []
    for _ in range(4000):
        V = quantum.haar_unitary(rng, N)
        values.append(np.real(np.vdot(V[:, 0], diag * V[:, 0])) ** 2)
    predicted = photonic_experiments.two_design_sum_sq(diag)
    assert abs(np.mean(values) - predicted) < 4 * np.std(values) / math.sqrt(
        len(values)
    )


def _present_positive_frequencies(model):
    frequencies, coefficients = model.fourier_coefficients()
    return {
        int(f) for f, c in zip(frequencies, coefficients) if f > 0 and abs(c) > 1e-10
    }


def test_mean_n0_readout_is_single_photon_and_parity_is_not():
    """Regression for the superseded readout (README): <n_0> of a Fock input only carries the
    single-photon differences |w_k - w_l| and f <= 2/n - 1; parity of n_0 reaches
    the full Fock spectrum {lambda(s) - lambda(t)}."""
    encoding, n, m = "exponential", 3, 4
    U1, U2 = _haar_pair(7, m)
    weights = np.zeros(m)
    encoded = photonic_merlin.encoding_weights(encoding, n, m)
    weights[: encoded.size] = encoded
    single = {int(abs(a - b)) for a in weights for b in weights if a != b}
    _, _, fock = photonic_experiments.photonic_spectrum(encoding, n, m)

    mean_model = photonic_merlin.PhotonicFourierModel(
        encoding, n, m, "mean_n0", U1=U1, U2=U2
    )
    assert _present_positive_frequencies(mean_model) <= single
    parity_model = photonic_merlin.PhotonicFourierModel(
        encoding, n, m, "parity_n0", U1=U1, U2=U2
    )
    assert _present_positive_frequencies(parity_model) == set(fock[:, 0].tolist())
    assert len(single) < fock.shape[0]

    x = torch.as_tensor(photonic_merlin.dft_grid(mean_model.width))
    with torch.no_grad():
        assert float(mean_model(x).max()) <= 2 / n - 1 + 1e-12
