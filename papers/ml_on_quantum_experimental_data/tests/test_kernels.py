from __future__ import annotations

import numpy as np
from lib.kernels import KernelRidge, RegressionKernel, dirichlet_raw


def test_dirichlet_factorization_matches_brute_force():
    rng = np.random.default_rng(0)
    a, b = rng.uniform(0, 2, (2, 4)), rng.uniform(0, 2, (3, 4))
    brute = np.zeros((2, 3))
    for p in range(2):
        for q in range(3):
            d = a[p] - b[q]
            for i in range(4):
                for j in range(4):
                    if i == j:
                        continue
                    for ki in range(-3, 4):
                        for kj in range(-3, 4):
                            brute[p, q] += np.cos(np.pi * (ki * d[i] + kj * d[j]))
    assert np.allclose(dirichlet_raw(a, b), brute)


def test_kernels_are_normalized_and_psd():
    x = np.random.default_rng(1).uniform(0, 2, (15, 11))
    for name, params in (
        ("gaussian", {}),
        ("dirichlet", {}),
        ("ntk", {"depth": 2, "w_std": 1.5, "b_std": 0.05}),
    ):
        kernel = RegressionKernel(name, params).fit(x)
        gram = kernel(x, x)
        assert np.allclose(np.diag(gram), 1.0)
        assert np.linalg.eigvalsh(0.5 * (gram + gram.T)).min() > -1e-8


def test_krr_interpolates_with_tiny_ridge():
    rng = np.random.default_rng(2)
    x, y = rng.uniform(0, 2, (10, 3)), rng.standard_normal((10, 2, 2))
    model = KernelRidge(RegressionKernel("gaussian"), 1e-10).fit(x, y)
    assert np.allclose(model.predict(x), y, atol=1e-5)
