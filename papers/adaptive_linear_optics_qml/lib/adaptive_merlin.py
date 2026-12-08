"""MerLin adaptation of the adaptive interferometer of Fig. 1 (Phase 04).

This is an adaptation, not the reproduction. The Phase 03 results come from
the independent NumPy oracle (``lib.fock``, ``lib.adaptive``) and the closed
forms (``lib.formulas``). This module builds the same physical device as a
``perceval.Experiment`` and simulates it with ``merlin.FeedForwardBlock``:

- U_0 is a ``pcvl.Unitary`` on all m modes;
- for stage j = 1..k, a ``pcvl.Detector.pnr()`` on mode j-1 is followed by a
  ``pcvl.FFCircuitProvider(1, 0, identity)`` holding one
  ``pcvl.Unitary(U_j(p_j))`` per outcome p_j = 0..n, acting on modes j..m-1.

Supported family (MerLin 0.4.1 limitations, pinned by
``tests/test_adaptive_merlin.py``):

- U_j may depend on the latest outcome p_j only ("last_outcome" family).
  Bug 1: a provider keyed on earlier outcomes is silently replaced by its
  all-zero default.
- n <= m - k. Bug 2: ``ValueError: Cannot place N photons into M modes``
  when more photons than remaining modes can survive to a later stage.
- k >= 1, because ``FeedForwardBlock`` requires a provider. k = 0 is checked
  against Perceval SLOS in the Phase 02 tests.

Hardware model: ideal, noise-free, lossless; PNR detection on the adaptive
modes; FOCK computation space (the only one ``FeedForwardBlock`` supports);
analytic probabilities, no shots.
"""

from __future__ import annotations

from itertools import product

import merlin as ML
import numpy as np
import perceval as pcvl
import torch

from .adaptive import AdaptiveInterferometer
from .fock import FockState, fock_basis

COMPUTATION_SPACE = ML.ComputationSpace.FOCK


def check_supported(device: AdaptiveInterferometer) -> None:
    """Raise ``ValueError`` unless MerLin 0.4.1 simulates this device correctly.

    The check enumerates every outcome prefix and verifies that U_j depends on
    p_j alone (bug 1). It also verifies 1 <= k and n <= m - k (bug 2).
    """
    m, n, k = device.num_modes, device.num_photons, device.num_adaptive
    if k < 1:
        raise ValueError(
            "The MerLin adaptation needs k >= 1 (FeedForwardBlock requires a provider)"
        )
    if n > m - k:
        raise ValueError(
            f"MerLin 0.4.1 FeedForwardBlock fails when n > m - k (got n={n}, m-k={m - k})"
        )
    for stage in range(2, k + 1):
        for detected in range(n + 1):
            for prefix in fock_basis(stage, detected):
                canonical = (0,) * (stage - 1) + (prefix[-1],)
                if not np.allclose(
                    device.stage_unitary(stage, prefix),
                    device.stage_unitary(stage, canonical),
                ):
                    raise ValueError(
                        f"U_{stage} depends on earlier outcomes (prefix {prefix}); MerLin 0.4.1 "
                        "FeedForwardBlock only supports the 'last_outcome' family"
                    )


def build_experiment(device: AdaptiveInterferometer) -> pcvl.Experiment:
    """Translate a supported adaptive interferometer into a Perceval experiment."""
    check_supported(device)
    m, n, k = device.num_modes, device.num_photons, device.num_adaptive
    experiment = pcvl.Experiment(m)
    experiment.add(0, pcvl.Unitary(pcvl.Matrix(device.stage_unitary(0, ()))))
    for stage in range(1, k + 1):
        measured_mode = stage - 1
        experiment.add(measured_mode, pcvl.Detector.pnr())
        provider = pcvl.FFCircuitProvider(
            1, 0, pcvl.Unitary(pcvl.Matrix(np.eye(m - stage, dtype=complex)))
        )
        for count in range(n + 1):
            canonical_prefix = (0,) * (stage - 1) + (count,)
            provider.add_configuration(
                [count],
                pcvl.Unitary(
                    pcvl.Matrix(device.stage_unitary(stage, canonical_prefix))
                ),
            )
        experiment.add(measured_mode, provider)
    return experiment


def _block(device: AdaptiveInterferometer, strategy) -> ML.FeedForwardBlock:
    return ML.FeedForwardBlock(
        build_experiment(device),
        input_state=list(device.input_state),
        computation_space=COMPUTATION_SPACE,
        measurement_strategy=strategy,
        dtype=torch.float64,
    )


def merlin_joint_probabilities(
    device: AdaptiveInterferometer,
) -> dict[tuple[int, ...], float]:
    """Pr_total[(p, s)] from ``MeasurementStrategy.probs()``, keyed by full m-mode occupation."""
    block = _block(device, ML.MeasurementStrategy.probs(COMPUTATION_SPACE))
    values = block()[0].detach().cpu().numpy()
    return {
        tuple(int(v) for v in key): float(p)
        for key, p in zip(block.output_keys, values, strict=True)
    }


def merlin_branch_states(
    device: AdaptiveInterferometer,
) -> dict[tuple[int, ...], FockState]:
    """Unnormalised branch states |psi_p> (Eq. 33) from ``MeasurementStrategy.amplitudes()``.

    MerLin returns, for each adaptive outcome, the branch probability and the
    normalised amplitudes over the m - k unmeasured modes. The amplitudes are
    ordered like ``lib.fock.fock_basis(m - k, remaining)``, which the tests
    verify element-wise against the oracle. They are rescaled by
    sqrt(branch probability) to match the paper's unnormalised |psi_p>.
    """
    k = device.num_adaptive
    block = _block(device, ML.MeasurementStrategy.amplitudes())
    states: dict[tuple[int, ...], FockState] = {}
    for key, probability, remaining, amplitudes in block():
        outcome = tuple(int(v) for v in key[:k])
        basis = fock_basis(device.num_modes - k, int(remaining))
        vector = amplitudes[0].detach().cpu().numpy() * np.sqrt(float(probability[0]))
        if len(vector) != len(basis):
            raise RuntimeError(
                f"MerLin branch {outcome} has {len(vector)} amplitudes; expected {len(basis)}"
            )
        states[outcome] = {
            occupation: complex(a) for occupation, a in zip(basis, vector, strict=True)
        }
    return states


def all_adaptive_outcome_pairs(num_photons: int, num_adaptive: int):
    """Yield every (p, q) with |p| = |q| over Phi_{k,r}, r = 0..n."""
    for detected in range(num_photons + 1):
        outcomes = fock_basis(num_adaptive, detected)
        yield from product(outcomes, outcomes)


def describe(device: AdaptiveInterferometer) -> dict:
    """Hardware-aware fields (Phase 4 reporting contract)."""
    m, n, k = device.num_modes, device.num_photons, device.num_adaptive
    return {
        "computation_space": "FOCK",
        "detector_model": f"PNR (pcvl.Detector.pnr) on adaptive modes 0..{k - 1}; final modes read as full Fock occupations (PNR)",
        "photons": n,
        "modes": m,
        "input_state": list(device.input_state),
        "encoding": "none (fixed Haar unitaries; no classical data)",
        "measurement_strategy": "MeasurementStrategy.probs(FOCK) and MeasurementStrategy.amplitudes()",
        "postselection": "none",
        "simulator": f"merlin {ML.__version__} FeedForwardBlock (analytic, CPU, float64/complex128); perceval {pcvl.__version__}",
        "shots": "n/a (analytic)",
        "adaptivity_family": "last_outcome (U_j depends on p_j only)",
    }
