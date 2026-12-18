from __future__ import annotations

import numpy as np
import pytest
from lib import data as data_lib
from lib import spt
from lib.mps import operator_expectation
from lib.shadows import PAULIS

I2, X, Y, Z = PAULIS


def _equal_up_to_phase(a, b):
    phase = np.vdot(a.reshape(-1), b.reshape(-1))
    return np.allclose(b, phase / abs(phase) * a)


@pytest.mark.parametrize("case", ["z2z2", "trs"])
def test_gates_respect_symmetry(case):
    rng = np.random.default_rng(0)
    xx, xi, ix = np.kron(X, X), np.kron(X, I2), np.kron(I2, X)
    for _ in range(200):
        g = spt.symmetric_gate(case, rng)
        if case == "z2z2":
            assert np.allclose(xi @ g @ xi, g) and np.allclose(ix @ g @ ix, g)
        else:
            assert _equal_up_to_phase(g, xx @ g.conj() @ xx)


def test_cluster_fixed_point_and_string_order():
    import quimb.tensor as qtn
    from lib.mps import from_quimb
    from lib.shadows import right_canonical

    n = 10
    circuit = qtn.CircuitMPS(n)
    for q in range(n):
        circuit.apply_gate("H", q)
    for start in (0, 1):
        for q in range(start, n, 2):
            circuit.apply_gate("CZ", q, (q + 1) % n)
    tensors = right_canonical(from_quimb(circuit.psi))
    for i in range(n):
        assert operator_expectation(
            tensors, {(i - 1) % n: Z, i: X, (i + 1) % n: Z}
        ).real == pytest.approx(1.0)
    state = spt.SPTState(tensors, 1)
    for length in (3, 5, 9):
        assert spt.noisy_string_order(state, 0, length, 0.0, "spt") == pytest.approx(
            1.0
        )


def test_calibration_metric_decreases_with_noise():
    values = [spt.raw_cluster_stabilizer(s) for s in (0.0, 1.0, 2.0)]
    assert values[0] == pytest.approx(1.0) and values[0] > values[1] > values[2]


def test_dataset_is_balanced_and_deterministic():
    cfg = {
        "data": {
            "spt": {
                "n_qubits": 8,
                "n_per_phase": 3,
                "n_snapshots": 10,
                "noise_scale": 1.0,
            }
        }
    }
    a, _ = data_lib.spt_dataset(cfg, "z2z2", 0)
    b, _ = data_lib.spt_dataset(cfg, "z2z2", 0)
    c, _ = data_lib.spt_dataset(cfg, "z2z2", 1)
    assert np.array_equal(a["bits"], b["bits"]) and np.array_equal(
        a["unitaries"], b["unitaries"]
    )
    assert not np.array_equal(a["bits"], c["bits"])
    assert a["labels"].sum() == 3 and len(a["labels"]) == 6
    assert a["bits"].shape == (6, 10, 8) and a["unitaries"].shape == (6, 10, 8, 2, 2)
    assert set(np.unique(a["bits"])) <= {0, 1}


@pytest.mark.parametrize("case", ["z2z2", "none"])
def test_fast_string_order_profile_matches_full_contraction(case):
    rng = np.random.default_rng(4)
    for phase in ("spt", "trivial"):
        state = spt.build_state(phase, case, 10, rng)
        lengths = spt.sop_lengths(10)
        profile = spt.noisy_string_order_profile(state, lengths, 1.1, phase)
        reference = [
            [spt.noisy_string_order(state, a, length, 1.1, phase) for a in range(10)]
            for length in lengths
        ]
        assert np.allclose(profile, reference, atol=1e-10)


def test_none_gate_set_default_is_unchanged_haar():
    # The primary "none" gates must not change when the sensitivity key exists.
    default = spt.symmetric_gate("none", np.random.default_rng(3))
    explicit = spt.symmetric_gate("none", np.random.default_rng(3), "haar")
    assert np.array_equal(default, explicit)
    assert np.allclose(default @ default.conj().T, np.eye(4))


def test_pauli_rotation_gates_are_single_pauli_rotations():
    rng = np.random.default_rng(4)
    paulis = [np.kron(a, b) for a in PAULIS for b in PAULIS]
    for _ in range(200):
        g = spt.symmetric_gate("none", rng, "pauli_rotation")
        assert np.allclose(g @ g.conj().T, np.eye(4))
        # exp(i theta P) = cos(theta) I + i sin(theta) P for a Pauli string P.
        cos_theta = (
            np.trace(g).real / 4 if not np.allclose(g, g[0, 0] * np.eye(4)) else None
        )
        if cos_theta is None:
            continue
        sin_part = (g - cos_theta * np.eye(4)) / 1j
        assert any(
            np.allclose(sin_part, np.trace(sin_part @ p).real / 4 * p) for p in paulis
        )


def test_unknown_none_gate_set_raises():
    with pytest.raises(ValueError, match="none_gate_set"):
        spt.symmetric_gate("none", np.random.default_rng(0), "clifford")


def test_none_gate_set_reaches_dataset_and_changes_states():
    gen = {"n_qubits": 8, "n_per_phase": 2, "n_snapshots": 10, "noise_scale": 1.0}
    haar, _ = data_lib.spt_dataset({"data": {"spt": dict(gen)}}, "none", 0)
    explicit_haar, _ = data_lib.spt_dataset(
        {"data": {"spt": {**gen, "none_gate_set": "haar"}}}, "none", 0
    )
    pauli, _ = data_lib.spt_dataset(
        {"data": {"spt": {**gen, "none_gate_set": "pauli_rotation"}}}, "none", 0
    )
    assert np.array_equal(haar["bits"], explicit_haar["bits"])
    assert not np.array_equal(haar["string_order"], pauli["string_order"])
