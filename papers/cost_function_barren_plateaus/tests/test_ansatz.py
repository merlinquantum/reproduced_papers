from __future__ import annotations

import common  # noqa: F401  (puts the paper package on sys.path)
import pytest
from cost_function_barren_plateaus.lib.ansatz import (
    BlockTarget,
    ala_layout,
    backward_light_cone,
    forward_light_cone,
    ryc_operations,
    ryc_parameter_count,
    select_target_block,
)


def test_ryc_ansatz_matches_fig4_counts():
    # Fig. 4 caption: two layers, n_A = 1, n_B = 10 -> 71 gates and 51 parameters.
    assert ryc_parameter_count(11, 2) == 51
    assert len(ryc_operations(11, 2)) == 71


def test_ryc_ansatz_layer_structure_matches_figure():
    operations = ryc_operations(11, 2)
    cz_pairs = [op.qubit for op in operations if op.kind == "cz"]
    assert cz_pairs == [0, 2, 4, 6, 8, 1, 3, 5, 7, 9] * 2
    ry_on_a = [op for op in operations if op.kind == "ry" and op.qubit == 0]
    assert len(ry_on_a) == 3  # initial + once per layer (first sublayer only)


def test_ala_last_layer_is_aligned_and_layers_alternate():
    layout = ala_layout(8, 3)
    assert layout[-1] == [0, 2, 4, 6]
    assert layout[-2] == [1, 3, 5]
    assert layout[0] == [0, 2, 4, 6]


def test_ala_rejects_odd_qubit_counts():
    with pytest.raises(ValueError):
        ala_layout(7, 2)


def test_light_cones_grow_by_one_block_per_layer():
    target = BlockTarget(layer=1, first_qubit=4)
    assert forward_light_cone(12, 3, target) == {2, 3, 4, 5, 6, 7}
    assert backward_light_cone(12, 3, BlockTarget(layer=3, first_qubit=4)) == {
        2,
        3,
        4,
        5,
        6,
        7,
    }


def test_target_selection_rules():
    assert select_target_block(8, 2, "first", "middle") == BlockTarget(1, 3)
    assert select_target_block(8, 2, "last", "middle") == BlockTarget(2, 2)
    with pytest.raises(ValueError):
        select_target_block(8, 2, 5, "middle")
