"""Parameter counts, slimmable widths, phase freezing and Eq. 21 aggregation."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from common import PROJECT_DIR  # noqa: F401  (puts the repo root and paper on sys.path)
from lib.federated import aggregate, local_update, training_phases
from lib.models import LinearSoftmax, SlimmableMLP, SlimmableQNN, build_model
from lib.simulator import pauli_expectations

SQNN_CFG = {
    "kind": "sqnn",
    "num_qubits": 4,
    "num_layers": 10,
    "beta": 1.6,
    "pole_trainable": True,
    "pole_init": [0.0, 0.0],
    "angle_init": "uniform",
    "angle_init_scale": 2 * math.pi,
    "encoder_layout": "row",
}


def make_sqnn(**overrides) -> SlimmableQNN:
    return build_model({**SQNN_CFG, **overrides}, 16, 4, torch.float64)


def test_sqnn_has_paper_parameter_counts():
    sizes = make_sqnn().group_sizes()
    assert sizes == {"pole": 2, "angle": 80}  # Sec. IV-A: 82 = 80 angle + 2 pole


def test_classical_controls_are_parameter_matched():
    slim = SlimmableMLP(
        16,
        4,
        hidden_units=4,
        narrow_hidden_units=2,
        local_training="slimmable_joint",
        dtype=torch.float64,
    )
    assert slim.group_sizes() == {"narrow": 46, "wide": 42}
    assert sum(slim.group_sizes().values()) == 88
    assert LinearSoftmax(16, 4, torch.float64).group_sizes() == {"all": 68}
    generator = torch.Generator().manual_seed(0)
    for model in (slim, LinearSoftmax(16, 4, torch.float64), make_sqnn()):
        params = model.init_parameters(generator)
        assert {k: v.numel() for k, v in params.items()} == model.group_sizes()


def test_sqnn_with_z_pole_reads_pauli_z():
    model = make_sqnn()
    generator = torch.Generator().manual_seed(3)
    params = model.init_parameters(generator)
    features = torch.rand(5, 16, dtype=torch.float64, generator=generator)
    from lib.simulator import apply_pqc, encode_features

    state = apply_pqc(
        encode_features(features, 4, torch.complex128, "row"),
        params["angle"].reshape(10, 4, 2),
    )
    expected = 1.6 * pauli_expectations(state)[:, :, 2]
    assert torch.allclose(model.logits(params, features), expected)


def test_narrow_width_ignores_wide_group():
    slim = SlimmableMLP(16, 4, 4, 2, "slimmable_joint", torch.float64)
    generator = torch.Generator().manual_seed(0)
    params = slim.init_parameters(generator)
    features = torch.rand(7, 16, dtype=torch.float64, generator=generator)
    narrow = slim.width_logits(params, features, full_width=False)
    changed = {**params, "wide": params["wide"] + 1.0}
    assert torch.allclose(
        narrow, slim.width_logits(changed, features, full_width=False)
    )
    assert not torch.allclose(
        slim.logits(params, features), slim.logits(changed, features)
    )


def test_pole_to_angle_phases_freeze_the_other_group():
    model = make_sqnn()
    generator = torch.Generator().manual_seed(4)
    params = model.init_parameters(generator)
    features = torch.rand(8, 16, dtype=torch.float64, generator=generator)
    labels = torch.randint(0, 4, (8,), generator=generator)
    after_pole, _ = local_update(
        model, params, features, labels, [("pole",)], 1, 4, 0.05, generator
    )
    assert torch.equal(after_pole["angle"], params["angle"])
    assert not torch.equal(after_pole["pole"], params["pole"])
    after_angle, _ = local_update(
        model, params, features, labels, [("angle",)], 1, 4, 0.05, generator
    )
    assert torch.equal(after_angle["pole"], params["pole"])
    assert not torch.equal(after_angle["angle"], params["angle"])


def test_training_phase_rules():
    assert training_phases("pole_to_angle", make_sqnn()) == [("pole",), ("angle",)]
    assert training_phases("joint", make_sqnn()) == [("pole", "angle")]
    assert training_phases("angle_only", make_sqnn(pole_trainable=False)) == [
        ("angle",)
    ]
    with pytest.raises(ValueError):
        training_phases("angle_only", make_sqnn())
    with pytest.raises(ValueError):
        training_phases("pole_to_angle", make_sqnn(pole_trainable=False))


def test_aggregate_is_group_wise_mean_over_receivers():
    groups = ("pole", "angle")
    global_params = {"pole": torch.zeros(2), "angle": torch.zeros(3)}
    local = [
        {"pole": torch.full((2,), float(n)), "angle": torch.full((3,), 10.0 * n)}
        for n in range(3)
    ]
    decoded = np.array([[True, True], [True, False], [False, False]])
    new = aggregate(global_params, local, decoded, groups)
    assert torch.allclose(new["pole"], torch.full((2,), 0.5))  # mean of devices 0, 1
    assert torch.allclose(new["angle"], torch.zeros(3))  # only device 0 (value 0)
    none_decoded = np.zeros((3, 2), dtype=bool)
    kept = aggregate(
        {"pole": torch.ones(2), "angle": torch.ones(3)}, local, none_decoded, groups
    )
    assert torch.equal(kept["pole"], torch.ones(2)) and torch.equal(
        kept["angle"], torch.ones(3)
    )
