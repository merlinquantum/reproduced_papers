"""Independent ETDRK4 solver for u_t + u u_x + u_xx + u_xxxx = 0 on a periodic grid.

Kassam & Trefethen (2005) fourth-order exponential time differencing with
contour-integral coefficients (M = 32 points). Used by the review diagnostics
to check the released KS data; it is not used for training.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

DEFAULT_DATA_FILE = "ks/KS_data_traj0000-0299.npy"


def default_data_path():
    """Released KS file under the repository data root."""
    from runtime_lib.data_paths import paper_data_dir

    return (
        paper_data_dir("QIML_spatiotemporal_chaos", None, ensure_exists=False)
        / DEFAULT_DATA_FILE
    )


def make_integrator(length: float, n_space: int = 512) -> Callable:
    """Return ``integrate(u0, duration, n_substeps)`` for domain length ``length``."""
    k = 2 * np.pi * np.fft.fftfreq(n_space, d=length / n_space)
    linear = k**2 - k**4
    nonlinear_factor = -0.5j * k
    cache: dict[float, tuple] = {}

    def coefficients(h: float) -> tuple:
        if h not in cache:
            roots = np.exp(1j * np.pi * (np.arange(1, 33) - 0.5) / 32)
            lr = h * linear[:, None] + roots[None, :]
            q = h * np.real(np.mean((np.exp(lr / 2) - 1) / lr, axis=1))
            f1 = h * np.real(
                np.mean((-4 - lr + np.exp(lr) * (4 - 3 * lr + lr**2)) / lr**3, axis=1)
            )
            f2 = h * np.real(np.mean((2 + lr + np.exp(lr) * (-2 + lr)) / lr**3, axis=1))
            f3 = h * np.real(
                np.mean((-4 - 3 * lr - lr**2 + np.exp(lr) * (4 - lr)) / lr**3, axis=1)
            )
            cache[h] = (np.exp(h * linear), np.exp(h * linear / 2), q, f1, f2, f3)
        return cache[h]

    def nonlinear(v_hat):
        return nonlinear_factor * np.fft.fft(np.real(np.fft.ifft(v_hat)) ** 2)

    def step(v, h):
        e, e2, q, f1, f2, f3 = coefficients(h)
        nv = nonlinear(v)
        a = e2 * v + q * nv
        na = nonlinear(a)
        b = e2 * v + q * na
        nb = nonlinear(b)
        c = e2 * a + q * (2 * nb - nv)
        nc = nonlinear(c)
        return e * v + nv * f1 + 2 * (na + nb) * f2 + nc * f3

    def integrate(u0, duration: float, n_substeps: int):
        v = np.fft.fft(u0)
        for _ in range(n_substeps):
            v = step(v, duration / n_substeps)
        return np.real(np.fft.ifft(v))

    return integrate
