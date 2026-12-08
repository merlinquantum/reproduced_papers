from __future__ import annotations

import pytest
import torch
from common import load_runtime_ready_config, mnist_is_available
from lib.data import amplitude_grid_shape, build_dataloader, encode_images_as_amplitudes

requires_mnist = pytest.mark.skipif(
    not mnist_is_available(),
    reason="MNIST is not under <data_root>/BP_identity_init/mnist (see README, Data).",
)


def test_amplitude_grid_matches_qubit_count():
    assert amplitude_grid_shape(10) == (32, 32)
    assert amplitude_grid_shape(3) == (4, 2)
    for num_qubits in range(2, 13):
        height, width = amplitude_grid_shape(num_qubits)
        assert height * width == 2**num_qubits


def test_encoded_images_are_unit_norm():
    images = torch.rand((5, 28, 28), generator=torch.Generator().manual_seed(0)) * 255
    for num_qubits in (2, 7, 10):
        amplitudes = encode_images_as_amplitudes(images, num_qubits, torch.float64)
        assert amplitudes.shape == (5, 2**num_qubits)
        assert torch.allclose(
            amplitudes.norm(dim=1), torch.ones(5, dtype=torch.float64)
        )


def test_all_zero_image_is_rejected():
    with pytest.raises(ValueError, match="all-zero"):
        encode_images_as_amplitudes(torch.zeros((1, 28, 28)), 4, torch.float64)


@requires_mnist
def test_one_training_batch_has_expected_structure():
    cfg = load_runtime_ready_config("fig2_original")
    loader = build_dataloader(cfg, split="train")
    amplitudes, is_even = next(iter(loader))
    assert len(loader.dataset) == 700
    assert amplitudes.shape == (32, 1024), amplitudes.shape
    assert amplitudes.dtype == torch.float64
    assert torch.allclose(amplitudes.norm(dim=1), torch.ones(32, dtype=torch.float64))
    assert is_even.shape == (32,)
    assert set(is_even.unique().tolist()) <= {0.0, 1.0}


@requires_mnist
def test_subset_is_deterministic_and_labels_follow_digit_parity():
    from lib.data import load_amplitude_dataset

    cfg = load_runtime_ready_config("fig2_reduced")
    first = load_amplitude_dataset(
        cfg["data"], cfg["data_root"], "train", 6, torch.float64
    )
    second = load_amplitude_dataset(
        cfg["data"], cfg["data_root"], "train", 6, torch.float64
    )
    assert torch.equal(first["source_indices"], second["source_indices"])
    assert torch.equal(first["is_even"], (first["digits"] % 2 == 0).to(torch.float64))
    assert first["amplitudes"].shape == (60, 64)
