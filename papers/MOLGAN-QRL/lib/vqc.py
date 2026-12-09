"""Quantum reward module (PennyLane VQC) for the MOLGAN-QRL reproduction.

Port of molgan_qrl/circuit.py from the paper's official code
(https://github.com/Ihebhergli22/MolGAN-QRL), with the paper-vs-code
discrepancy made explicit and configurable:

- ``trainable=False`` (default) reproduces the RELEASED code exactly: the
  VQC input and weights are detached before the QNode call, so the variational
  circuit parameters never receive gradients and only the trailing
  ``Linear(9, 1)`` learns. The paper, in contrast, states that the VQC
  parameters are optimized during training.
- ``trainable=True`` reproduces the paper's DESCRIPTION: gradients flow into
  the VQC weights through PennyLane's torch interface.

In both variants the input is the node matrix only, flattened and truncated
to its first 9 values, exactly as in the released code (the adjacency tensor
is ignored; the paper describes "molecular descriptors" with one qubit per
atom).
"""

from __future__ import annotations

import logging

import torch
from torch import nn

logger = logging.getLogger(__name__)

N_QUBITS = 9
N_LAYERS = 3


class QuantumLayer(nn.Module):
    """9-qubit VQC: angle embedding + strongly entangling layers + Z readout.

    Parameters
    ----------
    trainable : bool
        False reproduces the released code (detached weights and input; only
        the downstream linear layer learns). True lets gradients reach the
        VQC parameters, matching the paper's description.
    """

    def __init__(self, trainable=False):
        super().__init__()
        import pennylane as qml

        self.trainable = trainable
        # Weights layout follows the official code: (layers, wires, 3 angles),
        # the shape PennyLane's StronglyEntanglingLayers template expects.
        self.weights = nn.Parameter(
            torch.randn(N_LAYERS, N_QUBITS, 3), requires_grad=trainable
        )

        if trainable:
            dev = qml.device("default.qubit", wires=N_QUBITS)
            self.qnode = qml.QNode(self.quantum_circuit, dev, interface="torch")
        else:
            dev = qml.device("default.qubit", wires=N_QUBITS)
            self.qnode = qml.QNode(self.quantum_circuit, dev)

    def quantum_circuit(self, features, weights):
        import pennylane as qml

        qml.AngleEmbedding(features, wires=range(N_QUBITS))
        qml.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))
        return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

    def forward(self, x):
        import numpy as np

        # The 9-qubit simulation is CPU-bound (as in the paper, which used no
        # GPU for the quantum part), and PennyLane does not accept CUDA
        # tensors in the released numpy path. Compute on CPU, return on the
        # caller's device.
        device = x.device
        results = []
        for input_tensor in x.cpu():
            detached_input = (
                input_tensor.clone().detach().requires_grad_(False).to(torch.float64)
            )
            # The released code flattens the node matrix and keeps only the
            # first 9 values, one per qubit.
            if len(detached_input.shape) != 1 or detached_input.shape[0] != N_QUBITS:
                detached_input = torch.flatten(detached_input)[:N_QUBITS]
            if self.trainable:
                weights_arg = self.weights.to(torch.float64).cpu()
                quantum_output = self.qnode(detached_input, weights_arg)
                results.append(
                    torch.stack(quantum_output)
                    if not isinstance(quantum_output, torch.Tensor)
                    else quantum_output
                )
                continue

            detached_weights = self.weights.detach().cpu().numpy()
            if detached_weights.shape != (N_LAYERS, N_QUBITS, 3):
                detached_weights = detached_weights.reshape((N_LAYERS, N_QUBITS, 3))
            try:
                quantum_output = self.qnode(detached_input, detached_weights)
                results.append(quantum_output)
            except Exception as exc:
                # The released code prints and skips failed samples; we log at
                # DEBUG and skip, preserving its behaviour for the run while
                # keeping the failure visible in run.log.
                logger.debug("VQC sample failed and is skipped: %s", exc)
                continue

        if self.trainable and results and isinstance(results[0], torch.Tensor):
            return torch.stack(results).to(device=device, dtype=torch.float32)
        return torch.tensor(np.array(results), dtype=torch.float32).to(device)


class HybridModel(nn.Module):
    """VQC feature map followed by the classical readout Linear(9, 1).

    The sigmoid of the output is applied by the caller (as in the official
    solver), so the reward is bounded to [0, 1].
    """

    def __init__(self, trainable=False):
        super().__init__()
        self.quantum_layer = QuantumLayer(trainable=trainable)
        self.linear = nn.Linear(N_QUBITS, 1)

    def forward(self, x):
        x = self.quantum_layer(x)
        x = self.linear(x)
        return x
