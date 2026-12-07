"""Circuit drawings of the photonic architectures (utils/plot_photonic_circuits.py)."""

import sys

import pytest
from common import PROJECT_DIR
from PIL import Image

sys.path.insert(0, str(PROJECT_DIR / "utils"))
from lib.photonic_kernels import photonic_circuit_builder  # noqa: E402
from plot_photonic_circuits import (  # noqa: E402
    MAX_WIDTH_PIXELS,
    draw_circuits,
    first_interferometer,
)


def test_mesh_interferometer_is_a_full_clements_mesh():
    # 4 modes: m(m-1)/2 = 6 MZIs, each with two beam splitters.
    circuit = photonic_circuit_builder("PhotonicMesh", 3, 2, 0).to_pcvl_circuit()
    interferometer = first_interferometer(circuit)
    beam_splitters = [c for _, c in interferometer if type(c).__name__ == "BS"]
    assert interferometer.m == 4
    assert len(beam_splitters) == 12


def test_beamsplitter_circuit_has_no_interferometer_block():
    circuit = photonic_circuit_builder(
        "PhotonicBeamSplitter", 3, 2, 0
    ).to_pcvl_circuit()
    with pytest.raises(ValueError, match="no interferometer"):
        first_interferometer(circuit)


def test_draw_circuits_writes_two_compact_pngs(tmp_path):
    outputs = draw_circuits(tmp_path, num_features=2, num_layers=1, parameter_seed=0)
    assert [path.name for path in outputs] == [
        "photonic_beamsplitter_circuit.png",
        "photonic_mesh_interferometer.png",
    ]
    for path in outputs:
        with Image.open(path) as image:
            assert image.mode == "P"
            assert image.width <= MAX_WIDTH_PIXELS
