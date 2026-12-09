"""Check which shift rules give the gradient of the photonic Butterfly layer.

The paper's contribution is a cheap gradient on hardware: one shift rule per
gate and, for a layer of gates on disjoint pairs, one simultaneous shift for
the whole layer. This script tests whether that carries over to the photonic
adaptation of ``lib/models_merlin.py`` for three readouts of the same circuit:

``number_resolving``
    Mean photon number per mode (needs photon-number-resolving detectors).
``click``
    Probability that a threshold detector on the mode clicks, all shots kept.
``postselected``
    Occupation per mode among collision-free outcomes (all photons detected
    in distinct modes), the usual readout with threshold detectors. It is a
    ratio, so the shift rule is applied to numerator and denominator
    separately and combined with the quotient rule.

For every readout the exact gradient (automatic differentiation) is compared
with the equidistant-frequency shift rule for frequencies ``1..R`` (``2R``
circuits per gate), gate by gate and with the whole last layer shifted at
once. Everything is exact simulation without loss or shot noise.

The script also compares the ``UNBUNCHED`` output of MerLin for the
superposition ("magic") input with the collision-free distribution computed
from Perceval amplitudes, because the two differ.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

PAPER_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PAPER_DIR.parents[1]
# lib/__init__.py imports the shared runtime, which lives at the repository root.
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(PAPER_DIR))

import merlin as ml  # noqa: E402
import perceval as pcvl  # noqa: E402
from lib.circuit import butterfly_layers  # noqa: E402
from lib.models_merlin import (  # noqa: E402
    BLOCK_TERMS,
    INPUT_STATES,
    photonic_butterfly_circuit,
    photonic_input_state,
)

READOUTS = ("number_resolving", "click", "postselected")
# A beam splitter BS.Ry(theta) depends on theta / 2, so a probability can
# have half-integer frequencies in theta; both spacings are tested.
FREQUENCY_STEPS = (1.0, 0.5)


def shift_rule(
    max_frequency: int, frequency_step: float
) -> tuple[list[float], list[float]]:
    """Return shifts and weights of the equidistant-frequency shift rule.

    For ``f`` a trigonometric polynomial with frequencies
    ``frequency_step, 2 * frequency_step, ..., max_frequency``,
    ``f'(0) = sum_mu weight_mu * f(shift_mu)`` with
    ``2 * max_frequency / frequency_step`` terms. Step 1 and
    ``max_frequency = 1`` is the two-term rule ``(f(pi/2) - f(-pi/2)) / 2``.

    Parameters
    ----------
    max_frequency : int
        Highest frequency ``R``.
    frequency_step : float
        Spacing of the frequencies: 1.0 for integer frequencies, 0.5 when the
        function has period ``4 pi`` in the angle.

    Returns
    -------
    tuple[list[float], list[float]]
        Shifts and weights.
    """
    n_frequencies = round(max_frequency / frequency_step)
    # Rule for integer frequencies 1..n_frequencies of g(t) = f(t / step).
    unit_shifts = [
        (2 * term - 1) * math.pi / (2 * n_frequencies)
        for term in range(1, 2 * n_frequencies + 1)
    ]
    weights = [
        frequency_step
        * (-1) ** (term - 1)
        / (4 * n_frequencies * math.sin(shift / 2) ** 2)
        for term, shift in enumerate(unit_shifts, start=1)
    ]
    return [shift / frequency_step for shift in unit_shifts], weights


def _fock_probability_layer(n_modes: int, input_state: str) -> ml.QuantumLayer:
    """Photonic Butterfly returning the full Fock-space output distribution."""
    return ml.QuantumLayer(
        input_size=n_modes,
        circuit=photonic_butterfly_circuit(n_modes),
        input_state=photonic_input_state(n_modes, input_state),
        n_photons=n_modes // 2,
        trainable_parameters=["theta"],
        input_parameters=["x"],
        measurement_strategy=ml.MeasurementStrategy.probs(ml.ComputationSpace.FOCK),
        dtype=torch.float64,
    )


def _rate_selector(output_keys: list, readout: str) -> torch.Tensor:
    """Matrix mapping Fock-state probabilities to the measured rates.

    Columns are one rate per mode; ``postselected`` has one more column, the
    probability of a collision-free outcome (the denominator).
    """
    photons = torch.tensor(output_keys, dtype=torch.float64)  # (states, modes)
    if readout == "number_resolving":
        return photons
    if readout == "click":
        return (photons > 0).to(torch.float64)
    collision_free = (photons.max(dim=1).values <= 1).to(torch.float64)
    return torch.cat([photons * collision_free[:, None], collision_free[:, None]], 1)


def _output_and_gradient(
    rates: torch.Tensor, rate_gradient: torch.Tensor | None, readout: str
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Turn rates (and their derivative) into the readout (and its derivative)."""
    if readout != "postselected":
        return rates, rate_gradient
    numerator, denominator = rates[:, :-1], rates[:, -1:]
    output = numerator / denominator
    if rate_gradient is None:
        return output, None
    gradient = (
        rate_gradient[:, :-1] * denominator - numerator * rate_gradient[:, -1:]
    ) / denominator**2
    return output, gradient


def check_readout(
    n_modes: int, input_state: str, readout: str, seed: int, max_frequencies: list[int]
) -> dict:
    """Compare shift rules with the exact gradient for one readout.

    Parameters
    ----------
    n_modes : int
        Number of modes; ``n_modes / 2`` photons.
    input_state : str
        ``"magic"`` or ``"product"``.
    readout : str
        One of ``READOUTS``.
    seed : int
        Seed of the random angles and data phases.
    max_frequencies : list[int]
        Values of ``R`` to test.

    Returns
    -------
    dict
        Largest absolute errors against automatic differentiation.
    """
    torch.manual_seed(seed)
    layer = _fock_probability_layer(n_modes, input_state)
    selector = _rate_selector(layer.output_keys, readout)
    layers = butterfly_layers(n_modes)
    n_angles = sum(len(pairs) for pairs in layers)
    first_of_last_layer = n_angles - len(layers[-1])
    angle_parameter = next(p for p in layer.parameters() if p.numel() == n_angles)
    with torch.no_grad():
        angle_parameter.copy_(torch.rand_like(angle_parameter) * 2 * math.pi)
    angles = angle_parameter.detach().clone().reshape(-1)
    data_phases = math.pi * torch.rand(3, n_modes, dtype=torch.float64)

    def rates_at(values: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            angle_parameter.copy_(values.reshape(angle_parameter.shape))
            rates = (layer(data_phases) @ selector).clone()
            angle_parameter.copy_(angles.reshape(angle_parameter.shape))
        return rates

    output, _ = _output_and_gradient(layer(data_phases) @ selector, None, readout)
    exact = torch.zeros(*output.shape, n_angles, dtype=torch.float64)
    for sample, mode in itertools.product(range(output.shape[0]), range(n_modes)):
        (gradient,) = torch.autograd.grad(
            output[sample, mode], angle_parameter, retain_graph=True
        )
        exact[sample, mode] = gradient.reshape(-1)

    # Does an output depend on last-layer gates that do not touch its mode?
    # If it does, one simultaneous shift cannot separate the gates.
    other_pair_dependence = max(
        exact[:, mode, first_of_last_layer + gate].abs().max().item()
        for gate, pair in enumerate(layers[-1])
        for mode in range(n_modes)
        if mode not in pair
    )

    base_rates = rates_at(angles)
    rules = []
    for max_frequency, frequency_step in itertools.product(
        max_frequencies, FREQUENCY_STEPS
    ):
        shifts, weights = shift_rule(max_frequency, frequency_step)
        rate_gradient = torch.zeros(*base_rates.shape, n_angles, dtype=torch.float64)
        for angle_index in range(n_angles):
            direction = torch.zeros(n_angles, dtype=torch.float64)
            direction[angle_index] = 1.0
            for shift, weight in zip(shifts, weights):
                rate_gradient[..., angle_index] += weight * rates_at(
                    angles + shift * direction
                )
        _, single_gate = _output_and_gradient(
            base_rates[..., None], rate_gradient, readout
        )
        error = (single_gate - exact).abs()
        error_per_layer, start = [], 0
        for pairs in layers:
            error_per_layer.append(error[..., start : start + len(pairs)].max().item())
            start += len(pairs)

        whole_last_layer = torch.zeros(n_angles, dtype=torch.float64)
        whole_last_layer[first_of_last_layer:] = 1.0
        simultaneous_rates = sum(
            weight * rates_at(angles + shift * whole_last_layer)
            for shift, weight in zip(shifts, weights)
        )
        _, simultaneous = _output_and_gradient(base_rates, simultaneous_rates, readout)
        simultaneous_error = max(
            (simultaneous[:, mode] - exact[:, mode, first_of_last_layer + gate])
            .abs()
            .max()
            .item()
            for gate, pair in enumerate(layers[-1])
            for mode in pair
        )
        rules.append(
            {
                "max_frequency": max_frequency,
                "frequency_step": frequency_step,
                "circuits_per_gate": len(shifts),
                "single_gate_error_per_layer": error_per_layer,
                "simultaneous_last_layer_error": simultaneous_error,
            }
        )
    return {
        "input_state": input_state,
        "readout": readout,
        "exact_gradient_max": exact.abs().max().item(),
        "last_layer_dependence_on_other_pairs": other_pair_dependence,
        "rules": rules,
    }


def check_unbunched_superposition(n_modes: int, seed: int) -> dict:
    """Compare MerLin's ``UNBUNCHED`` output with collision-free postselection.

    The output amplitudes of every Fock component of the magic input are
    computed with Perceval's SLOS backend. Two collision-free distributions
    are built from them: the physical one (components added, then outcomes
    with two photons in a mode discarded, then normalised) and one where each
    component is normalised inside the collision-free space before the
    components are added.

    Parameters
    ----------
    n_modes : int
        Number of modes.
    seed : int
        Seed of the random angles and data phases.

    Returns
    -------
    dict
        Largest absolute probability difference of each candidate to MerLin.
    """
    torch.manual_seed(seed)
    layers = butterfly_layers(n_modes)
    n_angles = sum(len(pairs) for pairs in layers)
    angles = torch.rand(n_angles, dtype=torch.float64) * 2 * math.pi
    data_phases = math.pi * torch.rand(1, n_modes, dtype=torch.float64)
    layer = ml.QuantumLayer(
        input_size=n_modes,
        circuit=photonic_butterfly_circuit(n_modes),
        input_state=photonic_input_state(n_modes, "magic"),
        n_photons=n_modes // 2,
        trainable_parameters=["theta"],
        input_parameters=["x"],
        measurement_strategy=ml.MeasurementStrategy.probs(
            ml.ComputationSpace.UNBUNCHED
        ),
        dtype=torch.float64,
    )
    angle_parameter = next(p for p in layer.parameters() if p.numel() == n_angles)
    with torch.no_grad():
        angle_parameter.copy_(angles.reshape(angle_parameter.shape))
        merlin_probabilities = layer(data_phases)[0].numpy()
    collision_free_states = [tuple(key) for key in layer.output_keys]

    circuit = photonic_butterfly_circuit(n_modes)
    values = {f"theta_{index}": angles[index].item() for index in range(n_angles)}
    values.update({f"x_{mode}": data_phases[0, mode].item() for mode in range(n_modes)})
    for parameter in circuit.get_parameters():
        parameter.set_value(values[parameter.name])
    backend = pcvl.BackendFactory.get_backend("SLOS")
    backend.set_circuit(circuit)
    amplitudes_per_component = []
    for choice in itertools.product(BLOCK_TERMS, repeat=n_modes // 4):
        backend.set_input_state(
            pcvl.BasicState([photons for block in choice for photons in block])
        )
        amplitude_of = {tuple(s): complex(a) for s, a in backend.evolve()}
        amplitudes_per_component.append(
            [amplitude_of.get(state, 0.0) for state in collision_free_states]
        )
    amplitudes = np.array(amplitudes_per_component)

    def normalised(weights: np.ndarray) -> np.ndarray:
        return weights / weights.sum()

    physical = normalised(np.abs(amplitudes.sum(axis=0)) ** 2)
    component_norms = np.linalg.norm(amplitudes, axis=1, keepdims=True)
    per_component = normalised(np.abs((amplitudes / component_norms).sum(axis=0)) ** 2)
    occupation = np.array(collision_free_states, dtype=float)
    return {
        "merlin_version": ml.__version__,
        "perceval_version": pcvl.__version__,
        "n_collision_free_states": len(collision_free_states),
        "probability_gap_to_physical_postselection": float(
            np.abs(physical - merlin_probabilities).max()
        ),
        "probability_gap_to_per_component_normalisation": float(
            np.abs(per_component - merlin_probabilities).max()
        ),
        "occupation_gap_to_physical_postselection": float(
            np.abs((physical - merlin_probabilities) @ occupation).max()
        ),
    }


def to_markdown(report: dict) -> str:
    """Render the report as Markdown tables."""
    lines = [
        f"Photonic Butterfly, {report['n_modes']} modes, "
        f"{report['n_modes'] // 2} photons, seed {report['seed']}; exact simulation, "
        "no loss, no shot noise. Errors are the largest absolute difference to "
        "automatic differentiation.",
        "",
        "| Readout | Input | Max exact gradient | Last-layer dependence on other pairs | Frequencies up to (step) | Circuits per gate | Single-gate error per layer | Simultaneous last-layer error |",
        "|---|---|---:|---:|---|---:|---|---:|",
    ]
    for check in report["checks"]:
        for rule in check["rules"]:
            per_layer = ", ".join(
                f"{value:.1e}" for value in rule["single_gate_error_per_layer"]
            )
            lines.append(
                f"| `{check['readout']}` | {check['input_state']} | "
                f"{check['exact_gradient_max']:.1e} | "
                f"{check['last_layer_dependence_on_other_pairs']:.1e} | "
                f"{rule['max_frequency']} ({rule['frequency_step']}) | "
                f"{rule['circuits_per_gate']} | {per_layer} | "
                f"{rule['simultaneous_last_layer_error']:.1e} |"
            )
    unbunched = report["unbunched_superposition"]
    lines += [
        "",
        f"MerLin {unbunched['merlin_version']} `UNBUNCHED` probabilities for the "
        "magic input, largest absolute difference to distributions built from "
        f"Perceval {unbunched['perceval_version']} amplitudes:",
        "",
        "| Candidate | Max probability difference |",
        "|---|---:|",
        "| components added, collision-free outcomes kept, normalised (physical postselection) | "
        f"{unbunched['probability_gap_to_physical_postselection']:.1e} |",
        "| each component normalised in the collision-free space, then added | "
        f"{unbunched['probability_gap_to_per_component_normalisation']:.1e} |",
        "",
        "Largest difference in mode occupation to physical postselection: "
        f"{unbunched['occupation_gap_to_physical_postselection']:.1e}.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-modes", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--max-frequencies", type=int, nargs="+", required=True, help="values of R"
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        required=True,
        help="writes <prefix>.json and <prefix>.md",
    )
    args = parser.parse_args()
    report = {
        "n_modes": args.n_modes,
        "seed": args.seed,
        "scope": "exact simulation, no loss, no shot noise, MerLin adaptation only",
        "checks": [
            check_readout(
                args.n_modes, input_state, readout, args.seed, args.max_frequencies
            )
            for readout in READOUTS
            for input_state in INPUT_STATES
        ],
        "unbunched_superposition": check_unbunched_superposition(
            args.n_modes, args.seed
        ),
    }
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    args.output_prefix.with_suffix(".json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    markdown = to_markdown(report)
    args.output_prefix.with_suffix(".md").write_text(markdown, encoding="utf-8")
    print(markdown)


if __name__ == "__main__":
    main()
