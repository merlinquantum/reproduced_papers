"""Debug probe (not evidence): which inputs of the MerLin layers change the output, and how
the builder maps input features to phase shifters.

Run from the repository root::

    python papers/kqrc_qgp_energy_forecasting/utils/probe_merlin_inputs.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

PAPER_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER_DIR.parents[1]))
sys.path.insert(0, str(PAPER_DIR.parent))

from kqrc_qgp_energy_forecasting.lib import kqrc_merlin, qgp_merlin  # noqa: E402


def sensitivity(layer, base: torch.Tensor) -> list[float]:
    """Max |change| of |output|^2 when each input feature alone is shifted by 0.37."""
    with torch.no_grad():
        ref = layer(base).abs() ** 2
        out = []
        for i in range(base.shape[1]):
            x = base.clone()
            x[0, i] += 0.37
            out.append(float(((layer(x).abs() ** 2) - ref).abs().max()))
    return out


def main() -> None:
    torch.manual_seed(0)
    stream = kqrc_merlin.FeedforwardReservoirLayer(4, 2, mesh_seed=7, device="cpu")
    print("PKQRC input_size", stream.layer.input_size)
    print(
        "PKQRC specs",
        stream.layer.builder.angle_encoding_specs
        if hasattr(stream.layer, "builder")
        else "n/a",
    )
    base = torch.rand(1, stream.layer.input_size, dtype=torch.float64)
    print(
        "PKQRC sensitivity per input",
        [round(v, 5) for v in sensitivity(stream.layer, base)],
    )
    kernel = qgp_merlin.PhotonicProjectedKernel(
        5, 3, torch.pi, torch.Generator().manual_seed(0)
    )
    base = torch.rand(1, 10, dtype=torch.float64)
    print("PQGP input_size", kernel.layer.input_size)
    print(
        "PQGP sensitivity per input",
        [round(v, 5) for v in sensitivity(kernel.layer, base)],
    )
    with torch.no_grad():
        x = torch.rand(1, 5, dtype=torch.float64)
        ref = kernel.layer(torch.cat([x, x], -1)).abs() ** 2
        for label, inp in (
            ("uniform shift, first copy", torch.cat([x + 0.3, x], -1)),
            ("uniform shift, second copy", torch.cat([x, x + 0.3], -1)),
            ("uniform shift, both copies", torch.cat([x + 0.3, x + 0.3], -1)),
        ):
            print(
                "PQGP", label, float(((kernel.layer(inp).abs() ** 2) - ref).abs().max())
            )
        batch = torch.rand(7, 5, dtype=torch.float64)
        joint = kernel.layer(torch.cat([batch, batch], -1))
        alone = torch.cat(
            [kernel.layer(torch.cat([b[None], b[None]], -1)) for b in batch]
        )
        print("PQGP batch vs single max |diff|", float((joint - alone).abs().max()))
        sb = torch.rand(6, stream.layer.input_size, dtype=torch.float64)
        sj = stream.layer(sb)
        sa = torch.cat([stream.layer(r[None]) for r in sb])
        print("PKQRC batch vs single max |diff|", float((sj - sa).abs().max()))
    print("PQGP circuit:")
    print(
        kernel.layer.circuit.describe()
        if hasattr(kernel.layer.circuit, "describe")
        else kernel.layer.circuit
    )


if __name__ == "__main__":
    main()
