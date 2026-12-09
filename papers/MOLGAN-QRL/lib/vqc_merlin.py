"""Photonic (MerLin) quantum reward module for the MOLGAN-QRL reproduction.

Phase 4 adaptation (status: MERLIN_IMPLEMENTATION). This module mirrors the
native PennyLane VQC reward (``lib/vqc.py``) on a photonic substrate, keeping
the scientific role of the quantum reward network R^psi unchanged:

- input: the SAME truncated node-feature values (flattened node matrix,
  first 9 entries, as in the released code);
- circuit: 9 features angle-encoded on 9 optical modes, with a trainable
  MZI entangling mesh before and after the encoding;
- measurement: ``MeasurementStrategy.mode_expectations`` in the UNBUNCHED
  computation space (threshold detection) — 9 per-mode photon expectations,
  the photonic analogue of the native 9 PauliZ expectation values;
- readout: the SAME ``Linear(9, 1)`` head; the sigmoid is applied by the
  caller (the runner), exactly as for the native module;
- training semantics: ``trainable=False`` (default) mirrors the released
  code — the photonic parameters are frozen and only the linear readout
  learns; ``trainable=True`` lets gradients reach the MZI mesh.

Photonic assumptions (see LOG.md, Phase 4 Adaptation Plan): 4 photons in 9
modes, deterministic input state ``[0, 1, 0, 1, 0, 1, 0, 1, 0]`` (photons
spread across modes so the trainable mesh lies in the photon light-cone),
UNBUNCHED space, analytic simulation (shots=0), no postselection, no noise
model. The photonic simulation runs on CPU through Perceval (as the paper's
quantum part used no GPU); tensors are moved back to the caller's device.
"""

from __future__ import annotations

import torch
from torch import nn

N_MODES = 9
N_PHOTONS = 4
INPUT_STATE = [0, 1, 0, 1, 0, 1, 0, 1, 0]
ENCODING_SCALE = 1.0


class MerLinRewardModel(nn.Module):
    """Photonic reward network: MerLin QuantumLayer + Linear(9, 1) readout.

    Parameters
    ----------
    trainable : bool
        False mirrors the released code (frozen photonic parameters; only the
        downstream linear layer learns). True lets gradients reach the MZI
        mesh parameters, matching the paper's description of a trained VQC.
    n_modes : int
        Number of optical modes; equals the number of encoded features and
        measurement outputs (9, as the native 9-qubit VQC).
    n_photons : int
        Photon number (>= 2 for a scientific photonic run).
    input_state : sequence of int, optional
        Fock input state; defaults to photons on every other mode.
    encoding_scale : float
        Global scaling applied to the features before the angle mapping;
        1.0 encodes raw feature values as radians, as the native
        AngleEmbedding does.
    """

    def __init__(
        self,
        trainable=False,
        n_modes=N_MODES,
        n_photons=N_PHOTONS,
        input_state=None,
        encoding_scale=ENCODING_SCALE,
    ):
        super().__init__()
        import merlin as ml

        if n_photons < 2:
            raise ValueError("A scientific MerLin run requires at least 2 photons")
        self.trainable = trainable
        self.n_modes = n_modes
        self.n_photons = n_photons
        if input_state is None:
            input_state = [0] * n_modes
            for i in range(n_photons):
                input_state[2 * i + 1] = 1
        input_state = list(input_state)
        if len(input_state) != n_modes:
            raise ValueError(
                f"input_state must have one entry per mode ({n_modes}), got {len(input_state)}"
            )
        if sum(input_state) != n_photons:
            raise ValueError(
                f"input_state must hold {n_photons} photons, got {sum(input_state)}"
            )
        self.input_state = input_state
        self.encoding_scale = encoding_scale

        builder = ml.CircuitBuilder(n_modes=n_modes)
        builder.add_entangling_layer(trainable=True)
        builder.add_angle_encoding(modes=list(range(n_modes)), scale=encoding_scale)
        builder.add_entangling_layer(trainable=True)

        self.quantum_layer = ml.QuantumLayer(
            input_size=n_modes,
            builder=builder,
            input_state=input_state,
            n_photons=n_photons,
            measurement_strategy=ml.MeasurementStrategy.mode_expectations(
                computation_space=ml.ComputationSpace.UNBUNCHED,
            ),
        )
        if self.quantum_layer.output_size != n_modes:
            raise RuntimeError(
                "mode_expectations must yield one output per mode "
                f"({n_modes}), got {self.quantum_layer.output_size}"
            )
        if not trainable:
            for param in self.quantum_layer.parameters():
                param.requires_grad_(False)

        self.linear = nn.Linear(n_modes, 1)

    def forward(self, x):
        # The photonic simulation is CPU-bound through Perceval (as in the
        # paper, whose quantum part used no GPU). Compute on CPU and return
        # on the caller's device, mirroring lib/vqc.py.
        device = x.device
        feats = torch.flatten(x, start_dim=1)[:, : self.n_modes]
        if not self.trainable:
            feats = feats.detach()
        feats = feats.to("cpu", torch.float32)
        self.quantum_layer.to("cpu")
        quantum_output = self.quantum_layer(feats)
        if not self.trainable:
            quantum_output = quantum_output.detach()
        quantum_output = quantum_output.to(device)
        return self.linear(quantum_output)
