from __future__ import annotations

import numpy as np
import pytest
from lib import surface_code
from lib.mps import to_dense


@pytest.mark.parametrize("distance", [3, 5])
def test_stabilizer_counts_and_commutation(distance):
    stabs = surface_code.stabilizers(distance)
    assert len(stabs["X"]) == len(stabs["Z"]) == (distance**2 - 1) // 2
    for xs in stabs["X"]:
        for zs in stabs["Z"]:
            assert len(set(xs) & set(zs)) % 2 == 0


def test_logical_zero_is_stabilized():
    state = surface_code.logical_zero(3, dtype=np.complex128)
    for kind in ("X", "Z"):
        for support in surface_code.stabilizers(3)[kind]:
            assert surface_code.stabilizer_expectation(
                state, support, kind
            ) == pytest.approx(1.0)


def test_depth_zero_trivial_state_is_a_product_state():
    tensors = surface_code.trivial_state_mps(3, 0, np.random.default_rng(0))
    assert max(t.shape[2] for t in tensors) == 1


def test_mps_builders_match_statevector_builders():
    for builder_sv, builder_mps in (
        (
            lambda r: surface_code.trivial_state(3, 3, r),
            lambda r: surface_code.trivial_state_mps(3, 3, r),
        ),
        (
            lambda r: surface_code.control_state(3, r),
            lambda r: surface_code.control_state_mps(3, r),
        ),
    ):
        sv = builder_sv(np.random.default_rng(7)).reshape(-1)
        mps = to_dense(builder_mps(np.random.default_rng(7)))
        assert abs(abs(np.vdot(sv, mps)) - 1) < 1e-5


def test_calibration_metric_decreases_with_noise():
    values = [surface_code.raw_stabilizer_mean(5, s) for s in (0.0, 1.0, 3.0)]
    assert values[0] == pytest.approx(1.0) and values[0] > values[1] > values[2]
