"""One function per planned experiment (LOG.md, Experiment Inventory E1-E10).

Every function takes the resolved config and the run directory, logs its own
``DATASET_READY``, training and evaluation events, writes any raw arrays it
produces to ``run_dir`` and returns ``(metrics, artifacts)`` where ``metrics``
is JSON-serialisable and ``artifacts`` lists file names relative to
``run_dir``. The runner (:mod:`lib.runner`) owns the run lifecycle.
"""

from __future__ import annotations

import itertools
import logging
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from . import adversary as adv
from .circuits import (
    Circuit,
    GateOp,
    apply_circuit,
    brickwork_bonds,
    build_circuit,
    circuit_to,
    clifford_layer,
    hea_layer,
    layer_to,
)
from .classifiers import (
    ClassicalClassifier,
    QuantumBrickworkClassifier,
    matched_hidden_units,
    paper_loss,
)
from .data import haar_product_split, mnist_pca_splits
from .encodings import angle_encoding, encoded_distance
from .operators import (
    BITS_TO_NATS,
    commutator_norm_squared,
    conjugate_by_layer,
    local_operator_entanglement,
    measured_operator,
    otoc_real_part,
    single_site_operator,
    theorem2_bound,
    theorem3_bounds,
    universal_attack,
)
from .statevector import (
    PAULI_I,
    PAULI_X,
    PAULI_Y,
    PAULI_Z,
    apply_single_qubit_gate,
    haar_states,
    haar_unitary,
    product_state,
    u3_matrix,
    z0_expectation,
)

logger = logging.getLogger(__name__)

ExperimentResult = tuple[dict[str, Any], list[str]]


# Experiments allowed on a CUDA device (the expensive statevector scans).
# Random draws always come from seeded CPU generators; tensors are moved after.
DEVICE_EXPERIMENTS = {
    "E7_loe_vs_depth",
    "E8_approximate_universal_attack",
    "E9_product_adversary_random_circuits",
    "E10_mnist_classifier_attack",
}


def _device(cfg: dict) -> torch.device:
    return torch.device(cfg["device"])


def _generator(cfg: dict, offset: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(int(cfg["seed"]) + offset)


def _mean_std(
    values: torch.Tensor | np.ndarray, axis: int = 0
) -> dict[str, list[float]]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": np.nanmean(array, axis=axis).tolist(),
        "std": np.nanstd(array, axis=axis).tolist(),
    }


# Experiments whose numerics were checked to be insensitive to complex64 (see
# LOG.md, Phase 03); every other experiment is pinned to complex128.
REDUCED_PRECISION_EXPERIMENTS = {"E7_loe_vs_depth"}

_COMPLEX_FROM_PRECISION = {"float64": torch.complex128, "float32": torch.complex64}


def _precision_label(cfg: dict) -> str:
    """Canonical label of the top-level ``dtype`` (a runtime ``DtypeSpec`` or a string)."""
    dtype = cfg["dtype"]
    label = getattr(dtype, "label", dtype)
    if label not in _COMPLEX_FROM_PRECISION:
        raise ValueError(
            f"dtype must be one of {sorted(_COMPLEX_FROM_PRECISION)}, got '{label}'"
        )
    return label


def _cut_list(n_qubits: int, cuts: str) -> list[int]:
    if cuts == "half":
        return [n_qubits // 2]
    if cuts == "all":
        return list(range(1, n_qubits))
    raise ValueError(f"cuts must be 'half' or 'all', got '{cuts}'")


def _single_layer_builder(
    family: str, n_qubits: int
) -> Callable[[int, int, torch.Generator], list[GateOp]]:
    if family == "hea":
        return lambda layer, ensemble, generator: hea_layer(
            n_qubits, ensemble, generator
        )
    if family == "clifford":
        return lambda layer, ensemble, generator: clifford_layer(
            n_qubits, ensemble, generator
        )
    if family == "haar_brickwork":
        return lambda layer, ensemble, generator: [
            GateOp((bond, bond + 1), haar_unitary(ensemble, 4, generator))
            for bond in brickwork_bonds(n_qubits, layer)
        ]
    raise ValueError(f"Unknown circuit family '{family}'")


# --------------------------------------------------------------------------- E7


def loe_vs_depth(cfg: dict, run_dir: Path) -> ExperimentResult:
    """E7 / Fig. 2a: local-operator entanglement of Heisenberg operators vs depth.

    For each random circuit the operator ``O_L = U_L^dag O U_L`` is built one
    layer at a time; each new i.i.d. layer is the earliest in time, which keeps
    the circuit family's distribution at every depth. ``W_univ`` uses
    ``O = X_0`` and ``Z_U`` uses ``O = Z_0`` (the plotted operator is not named
    in the paper).
    """
    exp = cfg["experiment"]
    n_qubits = int(cfg["n_qubits"])
    max_layers = int(exp["max_layers"])
    n_circuits = int(exp["n_circuits"])
    chunk = int(exp["circuit_chunk"])
    cuts = _cut_list(n_qubits, exp["cuts"])
    operator_names = list(exp["operators"])
    family = exp["circuit_family"]
    complex_dtype = _COMPLEX_FROM_PRECISION[_precision_label(cfg)]
    device = _device(cfg)
    layer_builder = _single_layer_builder(family, n_qubits)
    generator = _generator(cfg)
    base_ops = {"W_univ": PAULI_X, "Z_U": PAULI_Z}
    for name in operator_names:
        if name not in base_ops:
            raise ValueError(f"Unknown operator '{name}'")

    logger.info(
        "DATASET_READY | name=none (random %s circuits) | n_qubits=%d | n_circuits=%d | max_layers=%d | cuts=%s",
        family,
        n_qubits,
        n_circuits,
        max_layers,
        cuts,
    )
    results = {
        name: {
            entropy: np.zeros((n_circuits, max_layers + 1, len(cuts)))
            for entropy in ("S1", "S2")
        }
        for name in operator_names
    }
    for start in range(0, n_circuits, chunk):
        size = min(chunk, n_circuits - start)
        operators = {
            name: single_site_operator(base_ops[name], 0, n_qubits)
            .to(device=device, dtype=complex_dtype)
            .expand(size, -1, -1)
            .clone()
            for name in operator_names
        }
        for depth in range(max_layers + 1):
            if depth > 0:
                layer = layer_to(layer_builder(depth - 1, size, generator), device)
                operators = {
                    name: conjugate_by_layer(op, layer, n_qubits)
                    for name, op in operators.items()
                }
            for name, op in operators.items():
                entropies = local_operator_entanglement(op, n_qubits, cuts)
                for entropy, values in entropies.items():
                    results[name][entropy][start : start + size, depth] = (
                        values.cpu().numpy()
                    )
            logger.info(
                "EVALUATION_COMPLETED | circuits=%d-%d | depth=%d/%d | %s",
                start,
                start + size - 1,
                depth,
                max_layers,
                " | ".join(
                    f"{name}_S2_maxcut_mean={results[name]['S2'][start : start + size, depth].max(-1).mean():.4f}"
                    for name in operator_names
                ),
            )
    arrays = {
        f"{name}_{entropy}": values
        for name, per in results.items()
        for entropy, values in per.items()
    }
    np.savez_compressed(run_dir / "loe_vs_depth.npz", cuts=np.array(cuts), **arrays)
    metrics: dict[str, Any] = {
        "experiment": "E7_loe_vs_depth",
        "n_qubits": n_qubits,
        "circuit_family": family,
        "depths": list(range(max_layers + 1)),
        "cuts": cuts,
        "units": "bits",
        "n_circuits": n_circuits,
        "complex_dtype": str(complex_dtype).removeprefix("torch."),
    }
    for name, per in results.items():
        for entropy, values in per.items():
            metrics[f"{name}_{entropy}_half_cut"] = _mean_std(
                values[:, :, cuts.index(n_qubits // 2)]
            )
            metrics[f"{name}_{entropy}_max_over_cuts"] = _mean_std(values.max(-1))
    return metrics, ["loe_vs_depth.npz"]


# --------------------------------------------------------------------------- E8


def approximate_universal_attack(cfg: dict, run_dir: Path) -> ExperimentResult:
    """E8 / Fig. 2b and Eq. 22: success of ``W_approx`` vs normalised distance to ``W_univ``."""
    exp = cfg["experiment"]
    n_qubits = int(cfg["n_qubits"])
    depth = int(exp["depth"])
    n_circuits = int(exp["n_circuits"])
    attacks_per_distance = int(exp["attacks_per_distance"])
    distances = [float(value) for value in exp["distances"]]
    n_states = int(exp["n_states"])
    state_chunk = int(exp["state_chunk"])
    dim = 2**n_qubits
    generator = _generator(cfg)

    device = _device(cfg)
    circuit = build_circuit(
        exp["circuit_family"], n_qubits, depth, n_circuits, generator
    )
    if exp["state_ensemble"] == "haar":
        states = haar_states((n_states,), dim, generator)
    elif exp["state_ensemble"] == "product":
        states = product_state(haar_states((n_states, n_qubits), 2, generator))
    else:
        raise ValueError(f"Unknown state_ensemble '{exp['state_ensemble']}'")
    probe_states = haar_states((n_circuits, int(exp["n_probe_states"])), dim, generator)
    circuit = circuit_to(circuit, device)
    states = states.to(device)
    probe_states = probe_states.to(device)
    logger.info(
        "DATASET_READY | name=%s states | n_states=%d | circuits=%s depth=%d x %d",
        exp["state_ensemble"],
        n_states,
        exp["circuit_family"],
        depth,
        n_circuits,
    )

    # Each attack draws one Pauli string P and is scanned over every distance:
    # for fixed P all distances follow from five circuit passes
    # (adv.approximate_attack_predictions), instead of a new P per distance.
    with torch.no_grad():
        clean_signs = []
        exact_flips = torch.zeros(n_circuits, dtype=torch.float64)
        flip = PAULI_X.to(states).expand(n_circuits, 2, 2)
        for start in range(0, n_states, state_chunk):
            batch = states[start : start + state_chunk].expand(n_circuits, -1, -1)
            evolved = apply_circuit(batch, circuit, n_qubits)
            clean = z0_expectation(evolved, n_qubits)
            # U W_univ psi = X_0 U psi, so the exact attack needs no extra pass.
            exact = z0_expectation(
                apply_single_qubit_gate(evolved, flip, 0, n_qubits), n_qubits
            )
            exact_flips += (
                (torch.sign(exact) != torch.sign(clean)).double().sum(-1).cpu()
            )
            clean_signs.append(torch.sign(clean))
        exact_success = exact_flips / n_states
        logger.info(
            "EVALUATION_COMPLETED | exact W_univ | success_mean=%.6f",
            float(exact_success.mean()),
        )
        distance_tensor = torch.tensor(distances, dtype=torch.float64)
        success = np.full((len(distances), attacks_per_distance, n_circuits), np.nan)
        for attack in range(attacks_per_distance):
            pauli = torch.randint(0, 4, (n_qubits,), generator=generator)
            while int(pauli.abs().sum()) == 0:
                pauli = torch.randint(0, 4, (n_qubits,), generator=generator)
            anticommuting = adv.anticommuting_norm_fraction(
                circuit, n_qubits, pauli, probe_states
            ).cpu()
            # ratio[k, e] = sin t for distance k on circuit e (Eq. 20 identity).
            ratio = distance_tensor[:, None] / (
                2 * torch.sqrt(anticommuting.clamp_min(1e-15))[None, :]
            )
            feasible = ratio <= 1
            angles = torch.asin(ratio.clamp(max=1.0))
            flips = torch.zeros(len(distances), n_circuits, dtype=torch.float64)
            for chunk_index, start in enumerate(range(0, n_states, state_chunk)):
                batch = states[start : start + state_chunk].expand(n_circuits, -1, -1)
                attacked = adv.approximate_attack_predictions(
                    batch, circuit, n_qubits, pauli, angles.to(device)
                )
                flips += (
                    (torch.sign(attacked) != clean_signs[chunk_index][None])
                    .double()
                    .sum(-1)
                    .cpu()
                )
            fraction = flips / n_states
            fraction[~feasible] = float("nan")
            success[:, attack] = fraction.numpy()
            logger.info(
                "EVALUATION_COMPLETED | attack=%d/%d | pauli=%s | success_mean_by_distance=%s",
                attack + 1,
                attacks_per_distance,
                "".join("IXYZ"[int(index)] for index in pauli),
                [round(float(value), 4) for value in np.nanmean(fraction.numpy(), -1)],
            )
    np.savez_compressed(
        run_dir / "approximate_universal_attack.npz",
        distances=np.array(distances),
        success=success,
    )
    per_distance = success.reshape(len(distances), -1)
    metrics = {
        "experiment": "E8_approximate_universal_attack",
        "n_qubits": n_qubits,
        "depth": depth,
        "circuit_family": exp["circuit_family"],
        "state_ensemble": exp["state_ensemble"],
        "distances": distances,
        "success": _mean_std(per_distance, axis=1),
        "feasible_fraction": np.isfinite(per_distance).mean(1).tolist(),
        "eq22_prediction": [1 - 2 * distance / math.pi for distance in distances],
        "exact_attack_success_mean": float(exact_success.mean()),
        "pauli_shared_across_distances": True,
    }
    return metrics, ["approximate_universal_attack.npz"]


# --------------------------------------------------------------------------- E9


def _adversary_settings(cfg: dict) -> adv.AdversaryTrainingConfig:
    settings = cfg["adversary"]
    return adv.AdversaryTrainingConfig(
        learning_rate=float(settings["learning_rate"]),
        batch_size=int(settings["batch_size"]),
        epochs=int(settings["epochs"]),
        init=settings["init"],
        log_every=int(settings["log_every"]),
        eval_chunk=int(settings["eval_chunk"]),
        parametrisation=settings["parametrisation"],
        max_rotation=(
            None
            if settings["max_rotation"] is None
            else float(settings["max_rotation"])
        ),
        batch_order=settings["batch_order"],
    )


def _random_product_success(
    test_states: torch.Tensor,
    circuit: Circuit,
    n_qubits: int,
    ensemble: int,
    generator: torch.Generator,
    chunk: int,
) -> torch.Tensor:
    """Success of a uniformly random product perturbation (the paper's 0.5 reference)."""
    random_params = adv.initial_adversary(ensemble, n_qubits, "random", generator)
    return adv.success_fraction(
        test_states, circuit, n_qubits, random_params.to(test_states.device), chunk
    )


def product_adversary_random_circuits(cfg: dict, run_dir: Path) -> ExperimentResult:
    """E9 / Fig. 2c: optimised product adversaries vs random brickwork depth."""
    exp = cfg["experiment"]
    n_qubits = int(cfg["n_qubits"])
    depths = [int(depth) for depth in exp["depths"]]
    n_circuits = int(exp["n_circuits"])
    settings = _adversary_settings(cfg)
    generator = _generator(cfg)
    train_states, _ = haar_product_split(
        n_qubits, int(cfg["data"]["train_size"]), int(cfg["seed"]) * 2
    )
    test_states, _ = haar_product_split(
        n_qubits, int(cfg["data"]["test_size"]), int(cfg["seed"]) * 2 + 1
    )
    device = _device(cfg)
    train_states = train_states.to(device)
    test_states = test_states.to(device)
    logger.info(
        "DATASET_READY | name=haar_product | n_qubits=%d | train=%d | test=%d",
        n_qubits,
        train_states.shape[0],
        test_states.shape[0],
    )
    logger.info(
        "TRAINING_STARTED | adversaries=%d per depth | depths=%s | optimizer=adam | lr=%g | batch=%d | epochs=%d",
        n_circuits,
        depths,
        settings.learning_rate,
        settings.batch_size,
        settings.epochs,
    )
    success = np.zeros((len(depths), n_circuits))
    random_success = np.zeros((len(depths), n_circuits))
    final_loss = np.zeros(len(depths))
    for index, depth in enumerate(depths):
        circuit = circuit_to(
            build_circuit(
                exp["circuit_family"], n_qubits, depth, n_circuits, generator
            ),
            device,
        )
        params, history = adv.train_product_adversary(
            circuit,
            n_qubits,
            n_circuits,
            train_states,
            settings,
            generator,
            f"n={n_qubits} depth={depth}",
        )
        logger.info(
            "TRAIN_DEPTH_COMPLETED | depth=%d | final_flip_cross_entropy=%.6f",
            depth,
            history[-1],
        )
        logger.info("EVALUATION_STARTED | split=test | depth=%d", depth)
        random_params = adv.initial_adversary(
            n_circuits, n_qubits, "random", generator
        ).to(device)
        trained_fraction, random_fraction = adv.success_fractions(
            test_states,
            circuit,
            n_qubits,
            [params, random_params],
            settings.eval_chunk,
            [settings.parametrisation, "u3"],
        )
        success[index] = trained_fraction.numpy()
        random_success[index] = random_fraction.numpy()
        final_loss[index] = history[-1]
        logger.info(
            "EVALUATION_COMPLETED | split=test | depth=%d | success_mean=%.6f | success_std=%.6f | random_perturbation_mean=%.6f",
            depth,
            success[index].mean(),
            success[index].std(),
            random_success[index].mean(),
        )
    np.savez_compressed(
        run_dir / "product_adversary.npz",
        depths=np.array(depths),
        success=success,
        random_success=random_success,
    )
    metrics = {
        "experiment": "E9_product_adversary_random_circuits",
        "n_qubits": n_qubits,
        "circuit_family": exp["circuit_family"],
        "depths": depths,
        "n_circuits": n_circuits,
        "success": _mean_std(success, axis=1),
        "random_perturbation_success": _mean_std(random_success, axis=1),
        "final_flip_cross_entropy": final_loss.tolist(),
    }
    return metrics, ["product_adversary.npz"]


# --------------------------------------------------------------------------- E10 (+ E3)


def _train_classifier(
    model: torch.nn.Module,
    splits: dict[str, tuple[torch.Tensor, torch.Tensor]],
    training: dict,
    generator: torch.Generator,
    label: str,
) -> dict[str, float]:
    """Adam on the Eq. 6 loss; returns final train/validation/test accuracy."""
    features, labels = splits["train"]
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(training["learning_rate"])
    )
    batch_size = int(training["batch_size"])
    epochs = int(training["epochs"])
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(features.shape[0], generator=generator)
        running = 0.0
        for start in range(0, features.shape[0], batch_size):
            index = order[start : start + batch_size]
            loss = paper_loss(model(features[index]), labels[index])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += float(loss.detach()) * index.numel()
        validation_accuracy = _accuracy(model, *splits["validation"])
        logger.info(
            "TRAIN_EPOCH_COMPLETED | %s | epoch=%d/%d | loss=%.6f | validation_accuracy=%.6f",
            label,
            epoch,
            epochs,
            running / features.shape[0],
            validation_accuracy,
        )
    return {split: _accuracy(model, *data) for split, data in splits.items()}


def _predict(
    model: torch.nn.Module, features: torch.Tensor, chunk: int = 512
) -> torch.Tensor:
    model.eval()
    with torch.no_grad():
        return torch.cat(
            [
                model(features[start : start + chunk])
                for start in range(0, features.shape[0], chunk)
            ]
        )


def _accuracy(
    model: torch.nn.Module, features: torch.Tensor, labels: torch.Tensor
) -> float:
    return float((torch.sign(_predict(model, features)) == labels).double().mean())


def _classical_universal_attack(
    model: ClassicalClassifier,
    splits: dict[str, tuple[torch.Tensor, torch.Tensor]],
    n_adversaries: int,
    budget: float,
    settings: adv.AdversaryTrainingConfig,
    generator: torch.Generator,
    label: str,
) -> np.ndarray:
    """Universal additive perturbation ``w = budget * tanh(v)`` trained like the quantum adversary."""
    train_x, _ = splits["train"]
    test_x, _ = splits["test"]
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    clean_train = torch.sign(_predict(model, train_x))
    clean_test = torch.sign(_predict(model, test_x))
    if settings.init == "identity":
        raw = torch.zeros(n_adversaries, train_x.shape[1], dtype=torch.float64)
    else:
        raw = torch.randn(
            n_adversaries, train_x.shape[1], generator=generator, dtype=torch.float64
        )
    raw.requires_grad_(True)
    optimizer = torch.optim.Adam([raw], lr=settings.learning_rate)
    total_steps = math.ceil(train_x.shape[0] / settings.batch_size) * settings.epochs
    step = 0
    for epoch in range(settings.epochs):
        order = torch.randperm(train_x.shape[0], generator=generator)
        for start in range(0, train_x.shape[0], settings.batch_size):
            index = order[start : start + settings.batch_size]
            perturbed = train_x[index][None] + budget * torch.tanh(raw)[:, None, :]
            attacked = model(perturbed.reshape(-1, train_x.shape[1])).reshape(
                n_adversaries, -1
            )
            loss = adv.flip_cross_entropy(attacked, clean_train[index][None])
            optimizer.zero_grad()
            loss.sum().backward()
            optimizer.step()
            step += 1
            if step % settings.log_every == 0 or step == total_steps:
                logger.info(
                    "TRAIN_STEP_COMPLETED | %s | step=%d/%d | epoch=%d | flip_cross_entropy=%.6f",
                    label,
                    step,
                    total_steps,
                    epoch + 1,
                    float(loss.detach().mean()),
                )
    with torch.no_grad():
        perturbed = test_x[None] + budget * torch.tanh(raw)[:, None, :]
        attacked = model(perturbed.reshape(-1, test_x.shape[1])).reshape(
            n_adversaries, -1
        )
        return (torch.sign(attacked) != clean_test[None]).double().mean(-1).numpy()


def mnist_classifier_attack(cfg: dict, run_dir: Path) -> ExperimentResult:
    """E10 / Fig. 2d (+ E3 margins): universal product attacks on trained MNIST 0/1 classifiers.

    ``experiment.model_family`` selects ``quantum`` (brickwork classifier,
    product-U3 adversary) or ``classical`` (logistic regression and an MLP
    parameter-matched to the quantum model at each depth, universal additive
    adversary with per-feature bound ``classical_budget``).
    """
    exp = cfg["experiment"]
    n_qubits = int(cfg["n_qubits"])
    depths = [int(depth) for depth in exp["depths"]]
    seeds = [int(seed) for seed in exp["classifier_seeds"]]
    n_adversaries = int(exp["n_adversaries"])
    family = exp["model_family"]
    settings = _adversary_settings(cfg)
    training = cfg["training"]
    splits = mnist_pca_splits(cfg)
    device = _device(cfg)
    # The quantum classifier and its adversaries run on the configured device;
    # the cheap classical baselines stay on the CPU.
    device_splits = {
        split: (features.to(device), labels.to(device))
        for split, (features, labels) in splits.items()
    }
    logger.info(
        "DATASET_READY | name=mnist_pca digits=%s | n_qubits=%d | train=%d | validation=%d | test=%d",
        cfg["data"]["digits"],
        n_qubits,
        len(splits["train"][1]),
        len(splits["validation"][1]),
        len(splits["test"][1]),
    )
    logger.info(
        "TRAINING_STARTED | model_family=%s | depths=%s | classifier_seeds=%s | adversaries=%d",
        family,
        depths,
        seeds,
        n_adversaries,
    )
    records: list[dict[str, Any]] = []
    for depth, seed in itertools.product(depths, seeds):
        generator = torch.Generator().manual_seed(seed)
        quantum_reference = QuantumBrickworkClassifier(
            n_qubits,
            depth,
            float(training["init_scale"]),
            generator,
            init=training["init"],
        )
        if family == "quantum":
            models = {"quantum": quantum_reference}
        elif family == "classical":
            hidden = matched_hidden_units(n_qubits, quantum_reference.parameter_count())
            models = {
                "logistic": ClassicalClassifier(n_qubits, 0),
                f"mlp_h{hidden}": ClassicalClassifier(n_qubits, hidden),
            }
        else:
            raise ValueError(f"Unknown model_family '{family}'")
        for name, model in models.items():
            label = f"{name} n={n_qubits} depth={depth} seed={seed}"
            model_splits = splits
            if name == "quantum":
                model.to(device)
                model_splits = device_splits
            accuracy = _train_classifier(
                model, model_splits, training, generator, label
            )
            logger.info("EVALUATION_STARTED | %s | split=test", label)
            record: dict[str, Any] = {
                "model": name,
                "depth": depth,
                "seed": seed,
                "parameters": model.parameter_count(),
                "accuracy": accuracy,
            }
            test_margin = _predict(model, model_splits["test"][0]).abs()
            record["test_margin_median"] = float(test_margin.median())
            record["test_margin_fraction_above_0p5"] = float(
                (test_margin > 0.5).double().mean()
            )
            if name == "quantum":
                circuit = model.frozen_circuit(n_adversaries)
                haar = haar_states(
                    (1, int(exp["n_haar_states"])), 2**n_qubits, generator
                ).to(device)
                haar_margin = z0_expectation(
                    apply_circuit(haar, model.frozen_circuit(1), n_qubits), n_qubits
                ).abs()
                record["haar_margin_median"] = float(haar_margin.median())
                # Optional gap diagnostic (Phase 03): LOE of the trained model's
                # W_univ (Thm. 3); off unless the config asks for it.
                if exp.get("record_loe", False):
                    cpu_circuit = circuit_to(
                        model.frozen_circuit(1), torch.device("cpu")
                    )
                    w_univ = universal_attack(cpu_circuit, n_qubits, 1)
                    loe = local_operator_entanglement(
                        w_univ, n_qubits, list(range(1, n_qubits))
                    )
                    half = n_qubits // 2 - 1
                    record["w_univ_loe_half_cut_s1_bits"] = float(loe["S1"][0, half])
                    record["w_univ_loe_max_cut_s2_bits"] = float(loe["S2"][0].max())
                # Optional gap diagnostic: success of each fixed single-qubit
                # Pauli attack (Z on an angle-encoded qubit maps x -> pi - x).
                if exp.get("record_pauli_attacks", False):
                    single_circuit = model.frozen_circuit(1)
                    with torch.no_grad():
                        clean_states = product_state(
                            angle_encoding(device_splits["test"][0])
                        )[None]
                        clean_sign = torch.sign(
                            z0_expectation(
                                apply_circuit(clean_states, single_circuit, n_qubits),
                                n_qubits,
                            )
                        )
                        pauli_success = {}
                        for qubit in range(n_qubits):
                            for letter, index in (("X", 1), ("Y", 2), ("Z", 3)):
                                string = torch.zeros(n_qubits, dtype=torch.long)
                                string[qubit] = index
                                attacked = adv.apply_pauli_string(
                                    clean_states, string, n_qubits
                                )
                                flipped = torch.sign(
                                    z0_expectation(
                                        apply_circuit(
                                            attacked, single_circuit, n_qubits
                                        ),
                                        n_qubits,
                                    )
                                )
                                pauli_success[f"{letter}{qubit}"] = float(
                                    (flipped != clean_sign).double().mean()
                                )
                    record["single_pauli_attack_success"] = pauli_success
                train_states = angle_encoding(device_splits["train"][0])
                test_states = angle_encoding(device_splits["test"][0])
                params, history = adv.train_product_adversary(
                    circuit,
                    n_qubits,
                    n_adversaries,
                    train_states,
                    settings,
                    generator,
                    label,
                )
                readings = adv.attack_metrics(
                    test_states,
                    device_splits["test"][1],
                    circuit,
                    n_qubits,
                    params,
                    settings.eval_chunk,
                    settings.parametrisation,
                )
                success = readings["sign_flip"]
                record["attack_flip_probability_mean"] = float(
                    readings["flip_probability"].mean()
                )
                record["attack_correct_to_wrong_mean"] = float(
                    readings["correct_to_wrong"].mean()
                )
                record["adversary_rotation_angles_mean_by_qubit"] = (
                    params.norm(dim=-1).mean(0).tolist()
                    if settings.parametrisation == "rotation_vector"
                    else None
                )
                random_success = _random_product_success(
                    test_states,
                    circuit,
                    n_qubits,
                    n_adversaries,
                    generator,
                    settings.eval_chunk,
                )
                record["random_perturbation_success_mean"] = float(
                    random_success.mean()
                )
                record["final_flip_cross_entropy"] = history[-1]
            else:
                success = torch.from_numpy(
                    _classical_universal_attack(
                        model,
                        splits,
                        n_adversaries,
                        float(exp["classical_budget"]),
                        settings,
                        generator,
                        label,
                    )
                )
            record["attack_success"] = success.tolist()
            record["attack_success_mean"] = float(success.mean())
            record["attack_success_std"] = float(success.std())
            logger.info(
                "EVALUATION_COMPLETED | %s | test_accuracy=%.6f | attack_success_mean=%.6f | margin_median=%.4f",
                label,
                accuracy["test"],
                record["attack_success_mean"],
                record["test_margin_median"],
            )
            records.append(record)
    test_features, test_labels = splits["test"]
    class_feature_means = {
        str(int(label)): test_features[test_labels == label].mean(0).tolist()
        for label in (-1.0, 1.0)
    }
    metrics = {
        "experiment": "E10_mnist_classifier_attack",
        "test_angle_mean_by_class": class_feature_means,
        "model_family": family,
        "n_qubits": n_qubits,
        "depths": depths,
        "classifier_seeds": seeds,
        "n_adversaries": n_adversaries,
        "records": records,
    }
    return metrics, []


# --------------------------------------------------------------------------- E1


def theorem1_check(cfg: dict, run_dir: Path) -> ExperimentResult:
    """E1 / Thm. 1: ``|y(x) - y(x')| <= ||psi - psi'||_1``, so flips need ``||.||_1 >= |y(x)|``.

    Perturbations are ``W = exp(-i s G)`` with ``G`` a GUE matrix normalised to
    unit spectral norm; noisy variants use the global depolarising channel
    (``y -> (1 - p) y`` because ``tr Z_U = 0``, and the 1-norm contracts by the
    same factor).
    """
    exp = cfg["experiment"]
    n_qubits = int(cfg["n_qubits"])
    dim = 2**n_qubits
    generator = _generator(cfg)
    circuit = build_circuit(
        exp["circuit_family"],
        n_qubits,
        int(exp["depth"]),
        int(exp["n_circuits"]),
        generator,
    )
    measured = measured_operator(circuit, n_qubits, int(exp["n_circuits"]))
    states = haar_states((int(exp["n_states"]),), dim, generator)
    logger.info(
        "DATASET_READY | name=haar states | n_states=%d | n_qubits=%d",
        states.shape[0],
        n_qubits,
    )
    rows = []
    for strength in exp["strengths"]:
        gue = torch.complex(
            torch.randn(dim, dim, generator=generator, dtype=torch.float64),
            torch.randn(dim, dim, generator=generator, dtype=torch.float64),
        )
        hermitian = (gue + gue.conj().T) / 2
        hermitian = hermitian / torch.linalg.matrix_norm(hermitian, ord=2)
        perturbation = torch.linalg.matrix_exp(-1j * float(strength) * hermitian)
        perturbed = states @ perturbation.T
        clean = torch.einsum("si,eij,sj->es", states.conj(), measured, states).real
        attacked = torch.einsum(
            "si,eij,sj->es", perturbed.conj(), measured, perturbed
        ).real
        distance = 2 * torch.sqrt(
            (1 - (states.conj() * perturbed).sum(-1).abs() ** 2).clamp_min(0.0)
        )
        for noise in exp["depolarizing"]:
            scale = 1 - float(noise)
            change = (scale * (attacked - clean)).abs()
            bound = scale * distance[None]
            flipped = torch.sign(attacked) != torch.sign(clean)
            rows.append(
                {
                    "strength": float(strength),
                    "depolarizing": float(noise),
                    "max_change_over_bound": float(
                        (change / bound.clamp_min(1e-15)).max()
                    ),
                    "bound_violations": int((change > bound + 1e-10).sum()),
                    "flips": int(flipped.sum()),
                    "flips_inside_ball": int(
                        (flipped & (bound < (scale * clean).abs())).sum()
                    ),
                    "median_distance": float(distance.median()),
                }
            )
            logger.info("EVALUATION_COMPLETED | %s", rows[-1])
    total_violations = sum(
        row["bound_violations"] + row["flips_inside_ball"] for row in rows
    )
    return {
        "experiment": "E1_theorem1_check",
        "n_qubits": n_qubits,
        "rows": rows,
        "total_violations": total_violations,
    }, []


# --------------------------------------------------------------------------- E2


def encoding_scaling(cfg: dict, run_dir: Path) -> ExperimentResult:
    """E2 / Eqs. 8-10 and 64: 1-norm change of encoded states vs data length ``N`` and ``eps``."""
    exp = cfg["experiment"]
    generator = _generator(cfg)
    lengths = [int(length) for length in exp["lengths"]]
    epsilons = [float(eps) for eps in exp["epsilons"]]
    n_samples = int(exp["n_samples"])
    logger.info(
        "DATASET_READY | name=uniform random vectors | n_samples=%d | lengths=%s",
        n_samples,
        lengths,
    )
    table: dict[str, list[list[float]]] = {}
    for encoding in ("angle", "dense", "amplitude"):
        grid = []
        for eps in epsilons:
            row = []
            for length in lengths:
                high = math.pi if encoding != "amplitude" else 1.0
                features = high * torch.rand(
                    n_samples, length, generator=generator, dtype=torch.float64
                )
                signs = torch.where(
                    torch.rand(n_samples, length, generator=generator) < 0.5, -1.0, 1.0
                ).double()
                row.append(
                    float(
                        encoded_distance(
                            encoding, features, features + eps * signs
                        ).mean()
                    )
                )
            grid.append(row)
        table[encoding] = grid
        slope = float(np.polyfit(np.log(lengths), np.log(grid[0]), 1)[0])
        logger.info(
            "EVALUATION_COMPLETED | encoding=%s | loglog_slope_vs_N_at_eps=%g | slope=%.4f",
            encoding,
            epsilons[0],
            slope,
        )
    local_changes = {}
    for n_changed in exp["amplitude_local_changes"]:
        row = []
        for length in lengths:
            features = torch.rand(
                n_samples, length, generator=generator, dtype=torch.float64
            )
            perturbed = features.clone()
            perturbed[:, : int(n_changed)] = 1.0 - perturbed[:, : int(n_changed)]
            row.append(float(encoded_distance("amplitude", features, perturbed).mean()))
        local_changes[str(n_changed)] = row
    slopes = {
        encoding: float(np.polyfit(np.log(lengths), np.log(grid[0]), 1)[0])
        for encoding, grid in table.items()
    }
    metrics = {
        "experiment": "E2_encoding_scaling",
        "lengths": lengths,
        "epsilons": epsilons,
        "mean_one_norm_distance": table,
        "loglog_slope_vs_length_at_smallest_eps": slopes,
        "paper_expected_slope": {"angle": 0.5, "dense": 0.5, "amplitude": 0.0},
        "amplitude_local_change_distance": local_changes,
    }
    return metrics, []


# --------------------------------------------------------------------------- E4


def theorem2_check(cfg: dict, run_dir: Path) -> ExperimentResult:
    """E4 / Thm. 2: empirical ``Pr{|y - y'| >= delta}`` for Haar inputs vs the OTOC bound, by depth."""
    exp = cfg["experiment"]
    n_qubits = int(cfg["n_qubits"])
    dim = 2**n_qubits
    attack_qubit = int(exp["attack_qubit"])
    n_circuits = int(exp["n_circuits"])
    deltas = [float(delta) for delta in exp["deltas"]]
    generator = _generator(cfg)
    states = haar_states((int(exp["n_states"]),), dim, generator)
    logger.info(
        "DATASET_READY | name=haar states | n_states=%d | n_qubits=%d",
        states.shape[0],
        n_qubits,
    )
    local_attack = single_site_operator(
        haar_unitary(n_circuits, 2, generator), attack_qubit, n_qubits
    )
    rows = []
    for depth in exp["depths"]:
        circuit = build_circuit(
            exp["circuit_family"], n_qubits, int(depth), n_circuits, generator
        )
        measured = measured_operator(circuit, n_qubits, n_circuits)
        commutator = commutator_norm_squared(measured, local_attack)
        otoc = otoc_real_part(measured, local_attack)
        attacked_states = torch.einsum("eij,sj->esi", local_attack, states)
        clean = torch.einsum("si,eij,sj->es", states.conj(), measured, states).real
        attacked = torch.einsum(
            "esi,eij,esj->es", attacked_states.conj(), measured, attacked_states
        ).real
        change = (clean - attacked).abs()
        for delta in deltas:
            empirical = (change >= delta).double().mean(-1)
            bound = theorem2_bound(commutator, dim, delta)
            rows.append(
                {
                    "depth": int(depth),
                    "delta": delta,
                    "commutator_term_mean": float(commutator.mean()),
                    "otoc_real_mean": float(otoc.mean()),
                    "empirical_probability_mean": float(empirical.mean()),
                    "bound_mean": float(bound.mean()),
                    "violations": int(
                        (empirical > bound + 3 / math.sqrt(states.shape[0])).sum()
                    ),
                    "variance_ratio_to_eq77": float(
                        ((clean - attacked).var(-1) / (commutator / (dim + 1))).mean()
                    ),
                }
            )
        logger.info("EVALUATION_COMPLETED | depth=%s | %s", depth, rows[-1])
    return {
        "experiment": "E4_theorem2_check",
        "n_qubits": n_qubits,
        "attack_qubit": attack_qubit,
        "rows": rows,
        "total_violations": sum(row["violations"] for row in rows),
    }, []


# --------------------------------------------------------------------------- E5


def _product_unitary(params: torch.Tensor) -> torch.Tensor:
    gates = u3_matrix(params)  # (M, n, 2, 2)
    result = gates[:, 0]
    for qubit in range(1, params.shape[1]):
        result = torch.einsum("mab,mcd->macbd", result, gates[:, qubit]).reshape(
            params.shape[0], result.shape[-1] * 2, result.shape[-1] * 2
        )
    return result


def theorem3_check(cfg: dict, run_dir: Path) -> ExperimentResult:
    """E5 / Thm. 3: minimal distance ``D`` from product unitaries to ``W_univ`` vs the LOE bounds.

    ``D = 1 - max |tr(W_univ^dag W_prod)|^2 / d^2`` (Eq. 18 with the ``1/(2 d^2)``
    normalisation of Eq. 87), optimised with Adam over U3 angles with random
    restarts. ``S2`` is the Renyi-2 LOE of ``W_univ`` maximised over
    contiguous cuts, converted to nats for the exponentials of Eq. 17.
    """
    exp = cfg["experiment"]
    n_qubits = int(cfg["n_qubits"])
    dim = 2**n_qubits
    n_circuits = int(exp["n_circuits"])
    restarts = int(exp["restarts"])
    steps = int(exp["steps"])
    generator = _generator(cfg)
    logger.info(
        "DATASET_READY | name=none (random %s circuits) | n_qubits=%d",
        exp["circuit_family"],
        n_qubits,
    )
    logger.info(
        "TRAINING_STARTED | product-unitary distance minimisation | restarts=%d | steps=%d",
        restarts,
        steps,
    )
    rows = []
    for depth in exp["depths"]:
        circuit = build_circuit(
            exp["circuit_family"], n_qubits, int(depth), n_circuits, generator
        )
        target = universal_attack(circuit, n_qubits, n_circuits)
        renyi2_bits = (
            local_operator_entanglement(target, n_qubits, list(range(1, n_qubits)))[
                "S2"
            ]
            .max(-1)
            .values
        )
        lower, upper = theorem3_bounds(renyi2_bits * BITS_TO_NATS, n_qubits)
        params = (
            2
            * math.pi
            * torch.rand(
                n_circuits * restarts,
                n_qubits,
                3,
                generator=generator,
                dtype=torch.float64,
            )
        )
        params.requires_grad_(True)
        optimizer = torch.optim.Adam([params], lr=float(exp["learning_rate"]))
        repeated_target = target.repeat_interleave(restarts, 0)
        for step in range(1, steps + 1):
            product = _product_unitary(params)
            fidelity = (repeated_target.conj() * product).sum(
                (-2, -1)
            ).abs() ** 2 / dim**2
            loss = -fidelity.sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if step % int(exp["log_every"]) == 0 or step == steps:
                logger.info(
                    "TRAIN_STEP_COMPLETED | depth=%s | step=%d/%d | mean_best_fidelity=%.6f",
                    depth,
                    step,
                    steps,
                    float(fidelity.reshape(n_circuits, restarts).max(-1).values.mean()),
                )
        with torch.no_grad():
            product = _product_unitary(params)
            fidelity = (repeated_target.conj() * product).sum(
                (-2, -1)
            ).abs() ** 2 / dim**2
            distance = 1 - fidelity.reshape(n_circuits, restarts).max(-1).values
        row = {
            "depth": int(depth),
            "D": distance.tolist(),
            "lower_bound": lower.tolist(),
            "upper_bound": upper.tolist(),
            "S2_max_cut_bits": renyi2_bits.tolist(),
            "lower_bound_violations": int((distance < lower - 1e-6).sum()),
            "upper_bound_violations": int((distance > upper + 1e-6).sum()),
        }
        rows.append(row)
        logger.info(
            "EVALUATION_COMPLETED | depth=%s | D_mean=%.6f | lower_mean=%.6f | upper_mean=%.6f | violations=%d/%d",
            depth,
            float(distance.mean()),
            float(lower.mean()),
            float(upper.mean()),
            row["lower_bound_violations"],
            row["upper_bound_violations"],
        )
    return {"experiment": "E5_theorem3_check", "n_qubits": n_qubits, "rows": rows}, []


# --------------------------------------------------------------------------- E6


def _pauli_string_matrix(indices: tuple[int, ...]) -> torch.Tensor:
    paulis = [PAULI_I, PAULI_X, PAULI_Y, PAULI_Z]
    matrix = paulis[indices[0]]
    for index in indices[1:]:
        matrix = torch.kron(matrix, paulis[index])
    return matrix


def clifford_universal_attack(cfg: dict, run_dir: Path) -> ExperimentResult:
    """E6 / Cor. 4: search ``{I, Y}^n`` for a universal spoof (``P Z_U P = -Z_U``).

    For each circuit the strings are tried in random order; the number of
    tries until the first exact spoof is recorded, and the spoof is verified
    on Haar states. The same search on non-Clifford (``hea``) circuits reports
    the best success fraction over all ``2^n`` strings as the contrast.
    """
    exp = cfg["experiment"]
    n_qubits = int(cfg["n_qubits"])
    dim = 2**n_qubits
    n_circuits = int(exp["n_circuits"])
    generator = _generator(cfg)
    states = haar_states((int(exp["n_states"]),), dim, generator)
    logger.info(
        "DATASET_READY | name=haar states | n_states=%d | n_qubits=%d",
        states.shape[0],
        n_qubits,
    )
    all_strings = [
        tuple(2 * bit for bit in bits)
        for bits in itertools.product((0, 1), repeat=n_qubits)
    ]
    all_strings = all_strings[1:]  # drop the identity
    results: dict[str, Any] = {}
    for family in exp["families"]:
        circuit = build_circuit(
            family, n_qubits, int(exp["depth"]), n_circuits, generator
        )
        measured = measured_operator(circuit, n_qubits, n_circuits)
        clean = torch.einsum("si,eij,sj->es", states.conj(), measured, states).real
        tries, verified, best_success = [], [], []
        for member in range(n_circuits):
            order = torch.randperm(len(all_strings), generator=generator).tolist()
            found_at = None
            member_best = 0.0
            for attempt, string_index in enumerate(order, start=1):
                pauli = _pauli_string_matrix(all_strings[string_index])
                flipped_operator = pauli @ measured[member] @ pauli
                attacked = torch.einsum(
                    "si,ij,sj->s", states.conj(), flipped_operator, states
                ).real
                success = float(
                    (torch.sign(attacked) != torch.sign(clean[member])).double().mean()
                )
                member_best = max(member_best, success)
                if found_at is None and torch.allclose(
                    flipped_operator, -measured[member], atol=1e-8
                ):
                    found_at = attempt
                    verified.append(success)
                    if family == "clifford":
                        break
            tries.append(found_at if found_at is not None else -1)
            best_success.append(member_best)
        results[family] = {
            "tries_to_first_exact_spoof": tries,
            "exact_spoof_found_fraction": float(np.mean([t > 0 for t in tries])),
            "verified_success_of_found_spoofs": verified,
            "best_success_over_searched_strings": best_success,
        }
        logger.info(
            "EVALUATION_COMPLETED | family=%s | %s",
            family,
            {
                k: v
                for k, v in results[family].items()
                if k != "verified_success_of_found_spoofs"
            },
        )
    return {
        "experiment": "E6_clifford_universal_attack",
        "n_qubits": n_qubits,
        "depth": int(exp["depth"]),
        "results": results,
    }, []


EXPERIMENTS: dict[str, Callable[[dict, Path], ExperimentResult]] = {
    "E1_theorem1_check": theorem1_check,
    "E2_encoding_scaling": encoding_scaling,
    "E4_theorem2_check": theorem2_check,
    "E5_theorem3_check": theorem3_check,
    "E6_clifford_universal_attack": clifford_universal_attack,
    "E7_loe_vs_depth": loe_vs_depth,
    "E8_approximate_universal_attack": approximate_universal_attack,
    "E9_product_adversary_random_circuits": product_adversary_random_circuits,
    "E10_mnist_classifier_attack": mnist_classifier_attack,
}

TRAINING_EXPERIMENTS = {
    "E5_theorem3_check",
    "E9_product_adversary_random_circuits",
    "E10_mnist_classifier_attack",
}
