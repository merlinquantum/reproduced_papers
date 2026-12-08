"""Circuit convention and the paper's infidelity bookkeeping."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from cayley_unitary_adapters_llm.lib.adapters import CayleyBlockDiagonal
from cayley_unitary_adapters_llm.lib.qpu import (
    gate_budget,
    output_magnitudes,
    paper_infidelity,
)


def test_unitary_gate_of_q_reproduces_adapter_magnitudes():
    torch.manual_seed(1)
    adapter = CayleyBlockDiagonal(4, 4, "abs", torch.float64)
    with torch.no_grad():
        adapter.skew_params.normal_(0, 0.8)
    block = adapter.blocks()[0].detach().numpy()
    x = np.array([0.3, -1.2, 0.5, 0.9])
    expected = adapter(torch.from_numpy(x)).detach().numpy()
    assert np.allclose(output_magnitudes(block, x), expected, atol=1e-10)
    # The transposed gate gives a different output for a generic block, so
    # the convention matters and is fixed by this test.
    assert not np.allclose(output_magnitudes(block.T, x), expected, atol=1e-3)


@pytest.mark.parametrize(
    ("n_sx", "n_cz", "n_qubits", "lambda_1q", "lambda_2q", "total", "readout"),
    [
        (20, 4, 2, 0.005, 0.007, 0.012, 0.014),
        (188, 45, 3, 0.045, 0.077, 0.119, 0.020),
        (992, 273, 4, 0.216, 0.385, 0.518, 0.027),
    ],
)
def test_paper_infidelity_reproduces_extended_data_table_4(
    n_sx, n_cz, n_qubits, lambda_1q, lambda_2q, total, readout
):
    values = paper_infidelity(n_sx, n_cz, n_qubits)
    assert values["lambda_1q"] == pytest.approx(lambda_1q, abs=6e-4)
    assert values["lambda_2q"] == pytest.approx(lambda_2q, abs=6e-4)
    assert values["total_lambda"] == pytest.approx(total, abs=6e-4)
    assert values["readout_error"] == pytest.approx(readout, abs=6e-4)


def test_gate_budget_transpiles_a_two_qubit_block_to_the_heron_basis():
    torch.manual_seed(2)
    adapter = CayleyBlockDiagonal(4, 4, "sign", torch.float64)
    with torch.no_grad():
        adapter.skew_params.normal_(0, 0.5)
    budget = gate_budget(
        adapter.blocks()[0].detach().numpy(), np.array([0.1, 0.4, -0.3, 0.8])
    )
    assert set(budget.counts) <= {
        "cz",
        "rx",
        "rz",
        "sx",
        "x",
        "measure",
        "reset",
        "barrier",
    }
    assert 1 <= budget.counts.get("cz", 0) <= 6
    assert 0 < budget.total_lambda < 0.05
