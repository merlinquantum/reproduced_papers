"""Draw the two photonic encoding architectures for the README.

Builds the circuits with ``lib.photonic_kernels.photonic_circuit_builder``
(the same code the runs use) and draws them with Perceval:

* ``photonic_beamsplitter_circuit.png``: the whole ``PhotonicBeamSplitter``
  circuit ``V_L P(x) ... V_1 P(x) V_0``;
* ``photonic_mesh_interferometer.png``: one fixed interferometer ``V_0`` of
  ``PhotonicMesh``. Its full circuit has the same skeleton, with a different
  random mesh for every ``V_l``.

The images are downscaled and stored with a 64-colour palette to keep them
small.

Example (paper folder)::

    python utils/plot_photonic_circuits.py --out-dir assets
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import perceval as pcvl  # noqa: E402
from perceval.rendering import Format  # noqa: E402
from PIL import Image  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_DIR.parents[1]
for path in (REPO_ROOT, PROJECT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from lib.photonic_kernels import photonic_circuit_builder  # noqa: E402

BEAMSPLITTER_FILE = "photonic_beamsplitter_circuit.png"
MESH_FILE = "photonic_mesh_interferometer.png"
MAX_WIDTH_PIXELS = 2600
PALETTE_COLOURS = 64


def first_interferometer(circuit: pcvl.Circuit) -> pcvl.Circuit:
    """Return the first sub-circuit, which is ``V_0`` of a ``PhotonicMesh`` circuit.

    Parameters
    ----------
    circuit : perceval.Circuit
        Circuit from ``photonic_circuit_builder(...).to_pcvl_circuit()``.

    Returns
    -------
    perceval.Circuit
        The first interferometer block.

    Raises
    ------
    ValueError
        If the circuit has no sub-circuit (e.g. ``PhotonicBeamSplitter``).
    """
    for _, component in circuit._components:
        if isinstance(component, pcvl.Circuit):
            return component
    raise ValueError("The circuit has no interferometer sub-circuit.")


def save_compact_png(circuit: pcvl.Circuit, path: Path) -> None:
    """Draw ``circuit`` to ``path`` as a downscaled palette PNG."""
    pcvl.pdisplay_to_file(
        circuit, str(path), output_format=Format.MPLOT, recursive=True
    )
    with Image.open(path) as image:
        image = image.convert("RGB")
        if image.width > MAX_WIDTH_PIXELS:
            height = round(image.height * MAX_WIDTH_PIXELS / image.width)
            image = image.resize((MAX_WIDTH_PIXELS, height), Image.LANCZOS)
        image.quantize(colors=PALETTE_COLOURS).save(path, optimize=True)


def draw_circuits(
    out_dir: Path, num_features: int, num_layers: int, parameter_seed: int
) -> list[Path]:
    """Write the two circuit figures to ``out_dir``.

    Parameters
    ----------
    out_dir : pathlib.Path
        Output directory, created if missing.
    num_features : int
        Number of encoded features ``d``; the circuits have ``d + 1`` modes.
    num_layers : int
        Number of re-uploading layers ``L``.
    parameter_seed : int
        Seed of the fixed random ``PhotonicMesh`` interferometers.

    Returns
    -------
    list of pathlib.Path
        The written files.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    beamsplitter = photonic_circuit_builder(
        "PhotonicBeamSplitter", num_features, num_layers, parameter_seed
    ).to_pcvl_circuit()
    mesh = photonic_circuit_builder(
        "PhotonicMesh", num_features, num_layers, parameter_seed
    ).to_pcvl_circuit()
    outputs = [out_dir / BEAMSPLITTER_FILE, out_dir / MESH_FILE]
    save_compact_png(beamsplitter, outputs[0])
    save_compact_png(first_interferometer(mesh), outputs[1])
    return outputs


def main(argv: list[str] | None = None) -> None:
    """Parse the arguments and write the figures."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--num-features", type=int, default=3)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--parameter-seed", type=int, default=0)
    args = parser.parse_args(argv)
    for path in draw_circuits(
        args.out_dir, args.num_features, args.num_layers, args.parameter_seed
    ):
        print(f"wrote {path} ({path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
