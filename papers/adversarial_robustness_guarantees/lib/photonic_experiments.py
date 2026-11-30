"""Phase 04 MerLin adaptation experiments (E11-E13), labelled as adaptations.

- E11: Fig. 2c analogue, product adversaries against random passive meshes.
- E12: Fig. 2d analogue, product adversaries against trained passive-mesh
  MNIST 0/1 classifiers.
- E13: Fig. 2a analogue, LOE of the photonic universal attack
  ``W_univ = U^dag SWAP_01 U`` on the photon sector.

Settings, seeds and decision rules are pre-registered in LOG.md (Phase 4
Adaptation Plan, 2026-11-27).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from . import photonic_merlin as pm
from .data import haar_product_split, mnist_pca_splits
from .experiments import (
    ExperimentResult,
    _adversary_settings,
    _device,
    _generator,
    _mean_std,
    _train_classifier,
)
from .statevector import haar_unitary

logger = logging.getLogger(__name__)


def hardware_fields(n_photons: int) -> dict:
    """Hardware-aware reporting fields shared by E11 and E12."""
    return {
        "computation_space": "FOCK (MerLin), marginalised to threshold clicks",
        "detector_model": "threshold",
        "n_photons": n_photons,
        "n_modes": 2 * n_photons,
        "input_state": [1, 0] * n_photons,
        "encoding": "dual-rail: BS.Ry(2x) then PS(phi) on each mode pair",
        "measurement_strategy": "MeasurementStrategy.probs(FOCK); y = P(click mode 0) - P(click mode 1)",
        "postselection": "none",
        "simulator": "MerLin analytic (exact probabilities, shots = 0)",
        "shots": None,
        "gradients": "exact autograd through the simulation",
        "photon_model": "indistinguishable, lossless, perfect sources",
    }


def photonic_product_adversary_random_meshes(
    cfg: dict, run_dir: Path
) -> ExperimentResult:
    """E11 / Fig. 2c analogue: product adversaries vs random passive mesh depth."""
    exp = cfg["experiment"]
    n_photons = int(cfg["n_qubits"])
    depths = [int(depth) for depth in exp["depths"]]
    n_circuits = int(exp["n_circuits"])
    settings = _adversary_settings(cfg)
    pm.validate_adversary_settings(settings)
    generator = _generator(cfg)
    device = _device(cfg)
    # Same states as E9: identical seeds and sizes, converted to dual rail.
    train_states, _ = haar_product_split(
        n_photons, int(cfg["data"]["train_size"]), int(cfg["seed"]) * 2
    )
    test_states, _ = haar_product_split(
        n_photons, int(cfg["data"]["test_size"]), int(cfg["seed"]) * 2 + 1
    )
    train_theta, train_phi = (t.to(device) for t in pm.dual_rail_angles(train_states))
    test_theta, test_phi = (t.to(device) for t in pm.dual_rail_angles(test_states))
    logger.info(
        "DATASET_READY | name=haar_product (dual rail) | n_photons=%d | n_modes=%d | train=%d | test=%d",
        n_photons,
        2 * n_photons,
        train_theta.shape[0],
        test_theta.shape[0],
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
    flip_probability = np.zeros((len(depths), n_circuits))
    random_success = np.zeros((len(depths), n_circuits))
    clean_median = np.zeros((len(depths), n_circuits))
    final_loss = np.zeros(len(depths))
    seconds = np.zeros(len(depths))
    for index, depth in enumerate(depths):
        started = time.perf_counter()
        circuit = pm.DualRailPhotonicCircuit(n_photons, depth).to(device)
        mesh = pm.haar_block_params(n_circuits, circuit.n_blocks, generator).to(device)
        params, history = pm.train_photonic_adversary(
            circuit,
            mesh,
            train_theta,
            train_phi,
            settings,
            generator,
            f"photons={n_photons} depth={depth}",
        )
        logger.info(
            "TRAIN_DEPTH_COMPLETED | depth=%d | final_flip_cross_entropy=%.6f",
            depth,
            history[-1],
        )
        logger.info("EVALUATION_STARTED | split=test | depth=%d", depth)
        random_params = pm.haar_adversary_params(n_circuits, n_photons, generator).to(
            device
        )
        readings = pm.photonic_attack_metrics(
            circuit,
            mesh,
            test_theta,
            test_phi,
            None,
            [params, random_params],
            settings.eval_chunk,
        )
        success[index] = readings["sign_flip"][0].numpy()
        flip_probability[index] = readings["flip_probability"][0].numpy()
        random_success[index] = readings["sign_flip"][1].numpy()
        clean_median[index] = readings["clean_abs_median"].numpy()
        final_loss[index] = history[-1]
        seconds[index] = time.perf_counter() - started
        logger.info(
            "EVALUATION_COMPLETED | split=test | depth=%d | success_mean=%.6f | success_std=%.6f | flip_probability_mean=%.6f | random_perturbation_mean=%.6f | clean_abs_median=%.6f | seconds=%.1f",
            depth,
            success[index].mean(),
            success[index].std(),
            flip_probability[index].mean(),
            random_success[index].mean(),
            clean_median[index].mean(),
            seconds[index],
        )
    np.savez_compressed(
        run_dir / "photonic_product_adversary.npz",
        depths=np.array(depths),
        success=success,
        flip_probability=flip_probability,
        random_success=random_success,
        clean_abs_median=clean_median,
    )
    metrics = {
        "experiment": "E11_photonic_product_adversary_random_meshes",
        "adaptation": "MerLin photonic adaptation of E9 / Fig. 2c (not the paper's model)",
        "n_qubits": n_photons,
        "depths": depths,
        "n_circuits": n_circuits,
        "success": _mean_std(success, axis=1),
        "flip_probability": _mean_std(flip_probability, axis=1),
        "random_perturbation_success": _mean_std(random_success, axis=1),
        "clean_abs_median": _mean_std(clean_median, axis=1),
        "final_flip_cross_entropy": final_loss.tolist(),
        "wall_clock_seconds_per_depth": seconds.tolist(),
        "hardware": hardware_fields(n_photons),
    }
    return metrics, ["photonic_product_adversary.npz"]


def photonic_mnist_attack(cfg: dict, run_dir: Path) -> ExperimentResult:
    """E12 / Fig. 2d analogue: trained passive-mesh MNIST classifiers under attack."""
    exp = cfg["experiment"]
    n_photons = int(cfg["n_qubits"])
    depths = [int(depth) for depth in exp["depths"]]
    n_adversaries = int(exp["n_adversaries"])
    settings = _adversary_settings(cfg)
    pm.validate_adversary_settings(settings)
    device = _device(cfg)
    splits = {
        name: (features.to(device), labels.to(device))
        for name, (features, labels) in mnist_pca_splits(cfg).items()
    }
    train_theta = 2 * splits["train"][0]
    test_theta = 2 * splits["test"][0]
    train_phi = torch.zeros_like(train_theta)
    test_phi = torch.zeros_like(test_theta)
    test_labels = splits["test"][1]
    logger.info(
        "DATASET_READY | name=mnist_pca digits=%s (dual rail) | n_photons=%d | n_modes=%d | train=%d | validation=%d | test=%d",
        cfg["data"]["digits"],
        n_photons,
        2 * n_photons,
        len(splits["train"][1]),
        len(splits["validation"][1]),
        len(splits["test"][1]),
    )
    logger.info(
        "TRAINING_STARTED | photonic mesh classifier | n_photons=%d | depths=%s | seeds=%s | epochs=%d | lr=%g | batch=%d",
        n_photons,
        depths,
        exp["classifier_seeds"],
        int(cfg["training"]["epochs"]),
        float(cfg["training"]["learning_rate"]),
        int(cfg["training"]["batch_size"]),
    )
    records = []
    for classifier_seed in exp["classifier_seeds"]:
        for depth in depths:
            started = time.perf_counter()
            label = f"photons={n_photons} depth={depth} seed={classifier_seed}"
            init_generator = torch.Generator().manual_seed(int(classifier_seed))
            model = pm.PhotonicMeshClassifier(n_photons, depth, init_generator).to(
                device
            )
            accuracy = _train_classifier(
                model,
                splits,
                cfg["training"],
                torch.Generator().manual_seed(int(classifier_seed) + 1000),
                label,
            )
            logger.info(
                "EVALUATION_COMPLETED | %s | classifier test_accuracy=%.6f",
                label,
                accuracy["test"],
            )
            mesh = model.mesh.detach()[None].expand(n_adversaries, -1).contiguous()
            adversary_generator = _generator(cfg, offset=int(classifier_seed))
            params, history = pm.train_photonic_adversary(
                model.circuit,
                mesh,
                train_theta,
                train_phi,
                settings,
                adversary_generator,
                label,
            )
            random_params = pm.haar_adversary_params(
                n_adversaries, n_photons, adversary_generator
            ).to(device)
            logger.info("EVALUATION_STARTED | split=test | %s | attack", label)
            readings = pm.photonic_attack_metrics(
                model.circuit,
                mesh,
                test_theta,
                test_phi,
                test_labels,
                [params, random_params],
                settings.eval_chunk,
            )
            record = {
                "seed": int(classifier_seed),
                "depth": depth,
                "parameters": model.parameter_count(),
                "accuracy": accuracy,
                "attack_success": readings["sign_flip"][0].tolist(),
                "attack_success_mean": float(readings["sign_flip"][0].mean()),
                "attack_flip_probability_mean": float(
                    readings["flip_probability"][0].mean()
                ),
                "attack_correct_to_wrong_mean": float(
                    readings["correct_to_wrong"][0].mean()
                ),
                "random_perturbation_success_mean": float(
                    readings["sign_flip"][1].mean()
                ),
                "test_margin_median": float(readings["clean_abs_median"][0]),
                "final_flip_cross_entropy": history[-1],
                "wall_clock_seconds": time.perf_counter() - started,
            }
            records.append(record)
            logger.info(
                "EVALUATION_COMPLETED | split=test | %s | accuracy=%.6f | sign_flip=%.6f | flip_probability=%.6f | correct_to_wrong=%.6f | random=%.6f | margin_median=%.6f",
                label,
                accuracy["test"],
                record["attack_success_mean"],
                record["attack_flip_probability_mean"],
                record["attack_correct_to_wrong_mean"],
                record["random_perturbation_success_mean"],
                record["test_margin_median"],
            )
    metrics = {
        "experiment": "E12_photonic_mnist_attack",
        "adaptation": "MerLin photonic adaptation of E10 / Fig. 2d (not the paper's model)",
        "n_qubits": n_photons,
        "depths": depths,
        "classifier_seeds": list(exp["classifier_seeds"]),
        "n_adversaries": n_adversaries,
        "records": records,
        "hardware": hardware_fields(n_photons),
    }
    return metrics, []


def photonic_loe(cfg: dict, run_dir: Path) -> ExperimentResult:
    """E13 / Fig. 2a analogue: half-cut LOE of ``W_univ = U^dag SWAP_01 U``."""
    exp = cfg["experiment"]
    n_photons = int(cfg["n_qubits"])
    n_modes = 2 * n_photons
    depths = [int(depth) for depth in exp["depths"]]
    n_meshes = int(exp["n_meshes"])
    cut_modes = 2 * (n_photons // 2)
    if cut_modes in (0, n_modes):
        raise ValueError(f"n_qubits must be >= 2 for a pair cut, got {n_photons}")
    generator = _generator(cfg)
    basis = pm.fock_basis(n_modes, n_photons)
    swap = pm.swap01_operator(basis)
    # Any local operator on the sector has this LOE (the sector projector is
    # not a product across the cut); W_univ is read against it.
    local_baseline = pm.sector_operator_entropies(swap, basis, cut_modes)
    logger.info(
        "DATASET_READY | name=random passive meshes | n_photons=%d | n_modes=%d | sector_dim=%d | cut_modes=%d | local_baseline_S2=%.4f",
        n_photons,
        n_modes,
        len(basis),
        cut_modes,
        local_baseline["S2"],
    )
    s1 = np.zeros((len(depths), n_meshes))
    s2 = np.zeros((len(depths), n_meshes))
    for index, depth in enumerate(depths):
        n_blocks = len(pm.mesh_block_modes(n_modes, depth))
        meshes = pm.haar_block_params(n_meshes, n_blocks, generator).numpy()
        for member, mesh in enumerate(meshes):
            fock = pm.fock_unitary(pm.mesh_unitary(mesh, n_modes, depth), basis)
            entropies = pm.sector_operator_entropies(
                fock.conj().T @ swap @ fock, basis, cut_modes
            )
            s1[index, member] = entropies["S1"]
            s2[index, member] = entropies["S2"]
        logger.info(
            "EVALUATION_COMPLETED | depth=%d | S1_mean=%.4f | S2_mean=%.4f | S2_std=%.4f",
            depth,
            s1[index].mean(),
            s2[index].mean(),
            s2[index].std(),
        )
    reference = haar_unitary(n_meshes, len(basis), generator).numpy()
    reference_s2 = np.array(
        [
            pm.sector_operator_entropies(
                unitary.conj().T @ swap @ unitary, basis, cut_modes
            )["S2"]
            for unitary in reference
        ]
    )
    logger.info(
        "EVALUATION_COMPLETED | reference=Haar on photon sector | S2_mean=%.4f | S2_std=%.4f",
        reference_s2.mean(),
        reference_s2.std(),
    )
    np.savez_compressed(
        run_dir / "photonic_loe.npz",
        depths=np.array(depths),
        s1=s1,
        s2=s2,
        reference_s2=reference_s2,
    )
    metrics = {
        "experiment": "E13_photonic_loe",
        "adaptation": "Fock-space LOE of the photonic universal attack (analogue of E7 / Fig. 2a)",
        "n_qubits": n_photons,
        "n_modes": n_modes,
        "sector_dimension": len(basis),
        "cut_modes": cut_modes,
        "depths": depths,
        "n_meshes": n_meshes,
        "w_univ_s1_bits": _mean_std(s1, axis=1),
        "w_univ_s2_bits": _mean_std(s2, axis=1),
        "local_operator_baseline_bits": local_baseline,
        "haar_sector_reference_s2_bits": {
            "mean": float(reference_s2.mean()),
            "std": float(reference_s2.std()),
        },
        "simulator": "exact permanents (numpy), not MerLin",
    }
    return metrics, ["photonic_loe.npz"]


PHOTONIC_EXPERIMENTS: dict[str, Callable[[dict, Path], ExperimentResult]] = {
    "E11_photonic_product_adversary_random_meshes": photonic_product_adversary_random_meshes,
    "E12_photonic_mnist_attack": photonic_mnist_attack,
    "E13_photonic_loe": photonic_loe,
}

PHOTONIC_DEVICE_EXPERIMENTS = {
    "E11_photonic_product_adversary_random_meshes",
    "E12_photonic_mnist_attack",
}
