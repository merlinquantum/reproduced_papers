"""Dual-rail photonic compilation of the paper's qubit circuit.

Unlike :mod:`lib.photonic_merlin` (a photonic-native analogue), this module
implements the *same* circuit as the paper, gate for gate, with dual-rail
photonic qubits:

- Qubit ``q`` is one photon in modes ``(2q, 2q + 1)``: ``|0> = |1,0>`` and
  ``|1> = |0,1>``. Qubit 0 is the most significant bit, as in
  :mod:`lib.statevector`.
- A rotation ``exp(-i theta V / 2)`` is linear optics on the two rails of the
  qubit: ``V = Y`` is ``BS.Ry(theta)``; ``V = X`` is ``BS.Rx(theta)`` between
  two fixed ``PS(pi)`` on the second rail (``BS.Rx(-theta)``); ``V = Z`` is
  ``PS(theta)`` on the second rail (equal up to a global phase). On a chip
  each of them is a Mach-Zehnder interferometer with phase shifters.
- The controlled-Z gate is not available deterministically in linear optics.
  It is the heralded Knill CZ of the Perceval catalog: two extra modes with
  one photon each per gate; the gate is applied exactly when both extra
  detectors click once, which happens with probability 2/27.
- The input ``sqrt(H)^n |0>`` is a fixed 2x2 unitary on every rail pair.

MerLin's ``QuantumLayer`` does not accept heralded or post-selected
experiments, so the whole linear circuit (data and herald modes) is simulated
with MerLin in the Fock space and the herald condition is applied here: keep
the outputs where every herald mode holds one photon and every rail pair holds
one photon, and renormalize. The kept weight is the success probability.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .circuits import (
    LayeredCircuit,
    build_circuit,
    expectation_and_gradient,
    run_circuit,
    sample_rotation_axes,
    sample_uniform_angles,
    sqrt_hadamard_state,
)
from .experiment_inputs import ANGLE_STREAM, STRUCTURE_STREAM, stream_generator
from .observables import zz_diagonal
from .statevector import AXIS_X, AXIS_Y, AXIS_Z

logger = logging.getLogger(__name__)

HERALDED_CZ_SUCCESS_PROBABILITY = 2 / 27
HERALD_MODES_PER_CZ = 2
HERALD_PHOTONS_PER_CZ = 2


@dataclass
class DualRailCircuit:
    """A compiled dual-rail circuit and how to read its outputs.

    Attributes
    ----------
    circuit : perceval.Circuit
        Linear circuit over data and herald modes; rotation ``k`` (layer-major,
        then qubit) is parameter ``phi_<k>``.
    input_occupation : list[int]
        Photon occupation at the input: ``|1,0>`` per qubit and one photon per
        herald mode.
    num_qubits : int
        Number of logical qubits.
    num_cz_gates : int
        Number of heralded CZ gates.
    herald_modes : list[int]
        Modes that must each hold exactly one photon for the run to count.
    """

    circuit: Any
    input_occupation: list[int]
    num_qubits: int
    num_cz_gates: int
    herald_modes: list[int]

    @property
    def num_modes(self) -> int:
        """Total number of optical modes (data and herald)."""
        return len(self.input_occupation)

    @property
    def num_photons(self) -> int:
        """Total number of photons (data and herald)."""
        return sum(self.input_occupation)


def sqrt_hadamard_matrix() -> np.ndarray:
    """Return the principal square root of the Hadamard matrix."""
    hadamard = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
    return ((1 + 1j) * np.eye(2) + (1 - 1j) * hadamard) / 2


def compile_dual_rail_circuit(
    axes: np.ndarray, cz_first: np.ndarray, *, with_sqrt_hadamard_input: bool
) -> DualRailCircuit:
    """Compile one layered qubit circuit to dual-rail linear optics.

    Parameters
    ----------
    axes : numpy.ndarray
        Integer array ``(layers, qubits)`` of rotation axes (0 = X, 1 = Y,
        2 = Z), one circuit (one trial of the paper).
    cz_first : numpy.ndarray
        Boolean array ``(layers,)``; True for adjoint layers, which apply the
        CZ ladder before their rotations.
    with_sqrt_hadamard_input : bool
        Prepend the fixed ``sqrt(H)`` on every qubit (the paper's product
        input). If False the input is ``|0...0>``.

    Returns
    -------
    DualRailCircuit
        The compiled circuit. Its rotation angles are the half-angle
        convention of the paper's simulator, ``exp(-i theta V / 2)``.

    Raises
    ------
    ValueError
        If an axis is not 0, 1 or 2.
    """
    import perceval as pcvl
    from perceval.components import catalog

    num_layers, num_qubits = axes.shape
    processor = pcvl.Processor("SLOS", 2 * num_qubits)
    if with_sqrt_hadamard_input:
        for qubit in range(num_qubits):
            processor.add(2 * qubit, pcvl.Unitary(pcvl.Matrix(sqrt_hadamard_matrix())))

    num_cz_gates = 0

    def add_cz_ladder() -> None:
        nonlocal num_cz_gates
        for qubit in range(num_qubits - 1):
            processor.add(2 * qubit, catalog["heralded cz"].build_processor())
            num_cz_gates += 1

    def add_rotation(layer: int, qubit: int) -> None:
        parameter = pcvl.P(f"phi_{layer * num_qubits + qubit:05d}")
        first_rail = 2 * qubit
        axis = int(axes[layer, qubit])
        if axis == AXIS_Y:
            processor.add(first_rail, pcvl.BS.Ry(theta=parameter))
        elif axis == AXIS_X:
            # exp(-i theta X / 2) = BS.Rx(-theta) = Z BS.Rx(theta) Z.
            processor.add(first_rail + 1, pcvl.PS(math.pi))
            processor.add(first_rail, pcvl.BS.Rx(theta=parameter))
            processor.add(first_rail + 1, pcvl.PS(math.pi))
        elif axis == AXIS_Z:
            # exp(-i theta Z / 2) = diag(1, exp(i theta)) up to a global phase.
            processor.add(first_rail + 1, pcvl.PS(parameter))
        else:
            raise ValueError(f"Unknown rotation axis {axis}.")

    for layer in range(num_layers):
        if bool(cz_first[layer]):
            add_cz_ladder()
        for qubit in range(num_qubits):
            add_rotation(layer, qubit)
        if not bool(cz_first[layer]):
            add_cz_ladder()

    herald_modes = sorted(processor.heralds)
    input_occupation = [1, 0] * num_qubits + [0] * (
        processor.circuit_size - 2 * num_qubits
    )
    for mode, photons in processor.heralds.items():
        input_occupation[mode] = photons
    return DualRailCircuit(
        circuit=processor.linear_circuit(),
        input_occupation=input_occupation,
        num_qubits=num_qubits,
        num_cz_gates=num_cz_gates,
        herald_modes=herald_modes,
    )


class DualRailSimulator:
    """MerLin simulation of a compiled dual-rail circuit with heralding.

    Parameters
    ----------
    compiled : DualRailCircuit
        Output of :func:`compile_dual_rail_circuit`.
    real_dtype : torch.dtype
        Real dtype of the simulation.
    device : torch.device
        Device of the simulation.
    """

    def __init__(
        self, compiled: DualRailCircuit, real_dtype: torch.dtype, device: torch.device
    ) -> None:
        import merlin as ML
        import perceval as pcvl

        self.compiled = compiled
        self._layer = ML.QuantumLayer(
            circuit=compiled.circuit,
            input_parameters=["phi"],
            input_state=pcvl.BasicState(compiled.input_occupation),
            measurement_strategy=ML.MeasurementStrategy.probs(ML.ComputationSpace.FOCK),
            device=device,
            dtype=real_dtype,
        )
        num_qubits = compiled.num_qubits
        output_keys = [tuple(key) for key in self._layer.output_keys]
        # Accepted outputs: one photon in every herald mode and exactly one
        # photon in every rail pair. Each maps to one qubit basis state.
        accepted_columns = []
        qubit_indices = []
        for column, occupation in enumerate(output_keys):
            if any(occupation[mode] != 1 for mode in compiled.herald_modes):
                continue
            pairs = [
                (occupation[2 * qubit], occupation[2 * qubit + 1])
                for qubit in range(num_qubits)
            ]
            if any(pair not in ((1, 0), (0, 1)) for pair in pairs):
                continue
            bits = [pair[1] for pair in pairs]
            accepted_columns.append(column)
            qubit_indices.append(
                sum(bit << (num_qubits - 1 - qubit) for qubit, bit in enumerate(bits))
            )
        order = np.argsort(qubit_indices)
        self._accepted_columns = torch.tensor(
            np.asarray(accepted_columns)[order], device=device
        )
        self.num_outputs = len(output_keys)

    def heralded_distribution(
        self, angles: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the heralded qubit distribution and the success probability.

        Parameters
        ----------
        angles : torch.Tensor
            Tensor ``(batch, layers * qubits)`` of rotation angles in
            layer-major order.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Probabilities ``(batch, 2**qubits)`` of the qubit basis states given
            that every herald fired, and the probability ``(batch,)`` of that
            event (all heralds fire and the data photons stay one per rail
            pair).
        """
        probabilities = self._layer(angles).to(angles.dtype)
        accepted = probabilities[:, self._accepted_columns]
        success = accepted.sum(dim=1)
        return accepted / success[:, None], success


def resource_count(num_qubits: int, num_layers: int) -> dict[str, Any]:
    """Count the photonic resources of the paper's circuit in this compilation.

    Parameters
    ----------
    num_qubits : int
        Number of qubits.
    num_layers : int
        Number of layers (each has ``num_qubits - 1`` CZ gates).

    Returns
    -------
    dict
        Modes, photons, CZ count and the probability that every heralded CZ
        succeeds without multiplexing or feed-forward, as a base-10 logarithm.
    """
    num_cz_gates = num_layers * (num_qubits - 1)
    return {
        "qubits": num_qubits,
        "layers": num_layers,
        "cz_gates": num_cz_gates,
        "modes": 2 * num_qubits + HERALD_MODES_PER_CZ * num_cz_gates,
        "photons": num_qubits + HERALD_PHOTONS_PER_CZ * num_cz_gates,
        "log10_all_heralds_succeed": num_cz_gates
        * math.log10(HERALDED_CZ_SUCCESS_PROBABILITY),
    }


def _single_trial_circuit(
    case: dict[str, Any], seed: int, trial: int, real_dtype: torch.dtype
) -> LayeredCircuit:
    num_layers = 2 * int(case["num_blocks"]) * int(case["block_depth"])
    axes = sample_rotation_axes(
        1,
        num_layers,
        int(case["num_qubits"]),
        stream_generator(seed, trial, STRUCTURE_STREAM),
    )
    angles = sample_uniform_angles(
        1,
        num_layers,
        int(case["num_qubits"]),
        stream_generator(seed, trial, ANGLE_STREAM),
        real_dtype,
    )
    return build_circuit(
        structure=case["structure"],
        init=case["init"],
        num_blocks=int(case["num_blocks"]),
        block_depth=int(case["block_depth"]),
        sampled_axes=axes,
        sampled_angles=angles,
        angle_scale=0.5,
        block_order="forward_then_adjoint",
    )


def run_dual_rail_check(
    cfg: dict[str, Any],
    run_dir: Path,
    real_dtype: torch.dtype,
    device: torch.device,
) -> dict[str, Any]:
    """Check the dual-rail compilation against the qubit simulator.

    For every configured case and trial, one layered circuit is drawn exactly
    as in the qubit experiments (same sampler, half-angle rotations, input
    ``sqrt(H)^n |0>``, observable ``Z_0 Z_1``), compiled to dual-rail linear
    optics with heralded CZ gates, and simulated with MerLin. The heralded
    distribution, the expectation value, its gradient with respect to every
    rotation angle (torch autograd through MerLin) and the herald success
    probability are compared with the qubit statevector simulator and with
    ``(2/27)**cz_gates``.

    Parameters
    ----------
    cfg : dict
        Resolved configuration. Uses ``seed``, ``trials`` and ``dual_rail``
        (``cases``: list of ``{name, num_qubits, num_blocks, block_depth,
        structure, init}``; ``resource_table``: list of ``{name, num_qubits,
        num_layers}``).
    run_dir : pathlib.Path
        Run directory (results go to ``metrics.json``).
    real_dtype : torch.dtype
        Real dtype of both simulations.
    device : torch.device
        Device of both simulations.

    Returns
    -------
    dict
        Per case: the largest differences over the trials, the simulated
        resources, and the hardware-aware description; plus the resource table
        of the paper-scale circuits.
    """
    seed = int(cfg["seed"])
    num_trials = int(cfg["trials"])
    dual_rail_cfg = cfg["dual_rail"]
    logger.info("DATASET_READY | dataset=none | split=none | images=0")

    cases: dict[str, Any] = {}
    for case in dual_rail_cfg["cases"]:
        started = time.perf_counter()
        num_qubits = int(case["num_qubits"])
        observable = zz_diagonal(num_qubits, (0, 1), real_dtype, device)
        input_state = sqrt_hadamard_state(1, num_qubits, real_dtype, device)
        worst = {
            "distribution": 0.0,
            "expectation": 0.0,
            "gradient": 0.0,
            "success_probability": 0.0,
            "identity_fidelity_deficit": 0.0,
        }
        gradient_scale = 0.0
        compiled = None
        simulator = None
        logger.info(
            "EVALUATION_STARTED | case=%s | qubits=%d | trials=%d",
            case["name"],
            num_qubits,
            num_trials,
        )
        for trial in range(num_trials):
            qubit_circuit = _single_trial_circuit(case, seed, trial, real_dtype)
            qubit_circuit.axes = qubit_circuit.axes.to(device)
            qubit_circuit.angles = qubit_circuit.angles.to(device)
            qubit_circuit.cz_first = qubit_circuit.cz_first.to(device)
            reference_expectation, reference_gradient = expectation_and_gradient(
                qubit_circuit, input_state, observable
            )
            with torch.no_grad():
                reference_state = run_circuit(qubit_circuit, input_state)[0, :, 0]
            reference_distribution = (
                reference_state.real.square() + reference_state.imag.square()
            )

            compiled = compile_dual_rail_circuit(
                qubit_circuit.axes[0].cpu().numpy(),
                qubit_circuit.cz_first.cpu().numpy(),
                with_sqrt_hadamard_input=True,
            )
            simulator = DualRailSimulator(compiled, real_dtype, device)
            angles = qubit_circuit.angles.reshape(1, -1).clone().requires_grad_(True)
            distribution, success = simulator.heralded_distribution(angles)
            expectation = (distribution * observable).sum(dim=1)
            (gradient,) = torch.autograd.grad(expectation.sum(), angles)

            expected_success = HERALDED_CZ_SUCCESS_PROBABILITY**compiled.num_cz_gates
            worst["distribution"] = max(
                worst["distribution"],
                float((distribution[0].detach() - reference_distribution).abs().max()),
            )
            worst["expectation"] = max(
                worst["expectation"],
                float((expectation.detach() - reference_expectation).abs().max()),
            )
            worst["gradient"] = max(
                worst["gradient"],
                float((gradient - reference_gradient.reshape(1, -1)).abs().max()),
            )
            worst["success_probability"] = max(
                worst["success_probability"],
                abs(float(success[0]) / expected_success - 1),
            )
            gradient_scale = max(gradient_scale, float(reference_gradient.abs().max()))
            if case["init"] == "identity_block":
                # The identity block must return the prepared input state.
                input_distribution = (
                    input_state[0, :, 0].real.square()
                    + input_state[0, :, 0].imag.square()
                )
                worst["identity_fidelity_deficit"] = max(
                    worst["identity_fidelity_deficit"],
                    float((distribution[0].detach() - input_distribution).abs().max()),
                )
        cases[case["name"]] = {
            "config": case,
            "trials": num_trials,
            "max_abs_difference_heralded_distribution": worst["distribution"],
            "max_abs_difference_expectation": worst["expectation"],
            "max_abs_difference_gradient": worst["gradient"],
            "largest_reference_gradient_magnitude": gradient_scale,
            "max_relative_difference_success_probability": worst["success_probability"],
            "max_abs_difference_from_input_distribution": (
                worst["identity_fidelity_deficit"]
                if case["init"] == "identity_block"
                else None
            ),
            "cz_gates": compiled.num_cz_gates,
            "success_probability": HERALDED_CZ_SUCCESS_PROBABILITY
            ** compiled.num_cz_gates,
            "hardware": {
                "computation_space": "FOCK (simulation), read out as DUAL_RAIL",
                "detector_model": (
                    "photon-number resolving on the herald modes (exactly one "
                    "photon each); one click per rail pair on the data modes"
                ),
                "photon_number": compiled.num_photons,
                "number_of_modes": compiled.num_modes,
                "input_state": compiled.input_occupation,
                "encoding": "dual-rail qubits (|0> = |1,0>, |1> = |0,1>); no data",
                "measurement_strategy": (
                    "MeasurementStrategy.probs(ComputationSpace.FOCK) on the full "
                    "linear circuit; heralding and dual-rail read-out applied to "
                    "the output patterns; observable Z0 Z1"
                ),
                "postselection": (
                    "heralding: one photon in each of the "
                    f"{len(compiled.herald_modes)} herald modes and one photon "
                    "per rail pair; kept probability (2/27)^cz_gates"
                ),
                "simulator_or_qpu": "MerLin simulator (analytic probabilities, no QPU)",
                "shot_count": "n/a (analytic)",
                "gradients": "exact, torch autograd through the simulation",
                "number_of_outputs": simulator.num_outputs,
                "wall_clock_seconds": time.perf_counter() - started,
                "seeds": [seed + 1000 * trial for trial in range(num_trials)],
            },
        }
        logger.info(
            "EVALUATION_COMPLETED | case=%s | modes=%d | photons=%d | cz=%d | "
            "max_diff_distribution=%.3e | max_diff_expectation=%.3e | "
            "max_diff_gradient=%.3e | success_rel_diff=%.3e",
            case["name"],
            compiled.num_modes,
            compiled.num_photons,
            compiled.num_cz_gates,
            worst["distribution"],
            worst["expectation"],
            worst["gradient"],
            worst["success_probability"],
        )

    return {
        "experiment": "dual_rail_check",
        "adaptation": (
            "dual-rail photonic compilation of the paper's qubit circuit, "
            "simulated with MerLin"
        ),
        "trials": num_trials,
        "heralded_cz_success_probability": HERALDED_CZ_SUCCESS_PROBABILITY,
        "cases": cases,
        "resource_table": {
            entry["name"]: resource_count(
                int(entry["num_qubits"]), int(entry["num_layers"])
            )
            for entry in dual_rail_cfg["resource_table"]
        },
    }
