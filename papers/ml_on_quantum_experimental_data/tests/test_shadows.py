from __future__ import annotations

import numpy as np
import quimb.tensor as qtn
from lib import shadows
from lib.mps import from_quimb, to_dense
from lib.surface_code import statevector_to_mps


def _cluster(n):
    circuit = qtn.CircuitMPS(n)
    for q in range(n):
        circuit.apply_gate("H", q)
    for q in range(n - 1):
        circuit.apply_gate("CZ", q, q + 1)
    return shadows.right_canonical(from_quimb(circuit.psi))


def test_haar_unitaries_are_unitary():
    u = shadows.haar_unitaries(np.random.default_rng(0), (50, 3))
    assert np.allclose(u @ np.conj(np.swapaxes(u, -1, -2)), np.eye(2), atol=1e-10)


def test_shadow_estimate_of_stabilizer_is_unbiased():
    tensors = _cluster(5)
    bits, unitaries = shadows.mps_shadow(
        tensors, 20_000, shadows.MeasurementNoise(), np.random.default_rng(1)
    )
    values = shadows.pauli_snapshot_values(bits, unitaries)
    samples = values[:, 1, 2] * values[:, 2, 0] * values[:, 3, 2]  # Z1 X2 Z3
    assert abs(samples.mean() - 1.0) < 3 * samples.std() / np.sqrt(len(samples))


def test_mps_and_statevector_samplers_agree():
    rng = np.random.default_rng(2)
    tensors = _cluster(4)
    state = to_dense(tensors).reshape((2,) * 4)
    fixed = shadows.haar_unitaries(rng, (4,))
    unitaries = np.broadcast_to(fixed, (20_000, 4, 2, 2)).copy()
    f_mps = shadows.sample_mps(tensors, unitaries, rng)
    f_sv = shadows.sample_statevector(state, unitaries[:3000], rng)
    weights = 2 ** np.arange(3, -1, -1)
    p_mps = np.bincount(f_mps @ weights, minlength=16) / len(f_mps)
    p_sv = np.bincount(f_sv @ weights, minlength=16) / len(f_sv)
    assert np.abs(p_mps - p_sv).max() < 0.04


def test_statevector_to_mps_roundtrip():
    rng = np.random.default_rng(3)
    state = rng.standard_normal(32) + 1j * rng.standard_normal(32)
    state /= np.linalg.norm(state)
    assert abs(abs(np.vdot(state, to_dense(statevector_to_mps(state)))) - 1) < 1e-10


def test_virtual_gates_match_physical_gates():
    rng = np.random.default_rng(4)
    tensors = _cluster(3)
    gates = shadows.haar_unitaries(rng, (3,))
    state = to_dense(tensors).reshape((2,) * 3)
    for q in range(3):
        state = np.moveaxis(np.tensordot(gates[q], state, axes=([1], [q])), 0, q)
    b1, u1 = shadows.statevector_shadow(state, 30_000, shadows.MeasurementNoise(), rng)
    b2, u2 = shadows.mps_shadow(tensors, 30_000, shadows.MeasurementNoise(), rng)
    u2 = shadows.apply_virtual_gates(u2, gates)
    est = [
        (
            shadows.pauli_snapshot_values(b, u)[:, 0, 2]
            * shadows.pauli_snapshot_values(b, u)[:, 1, 0]
        ).mean()
        for b, u in ((b1, u1), (b2, u2))
    ]
    assert abs(est[0] - est[1]) < 0.15


def test_shadow_kernel_is_symmetric():
    rng = np.random.default_rng(5)
    vecs = [
        shadows.snapshot_vectors(
            *shadows.mps_shadow(_cluster(4), 30, shadows.MeasurementNoise(), rng)[::-1][
                ::-1
            ]
        )
        for _ in range(3)
    ]
    gram = shadows.shadow_gram(vecs, None, 1.0, 1.0)
    assert np.allclose(gram, gram.T)
    assert np.all(gram > 0)
