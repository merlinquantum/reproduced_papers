"""Experiment implementations called by :mod:`lib.runner`.

Each ``run_*`` returns ``(metrics, dataset_identity)`` and logs the lifecycle
events required by the experiment-logging contract (``DATASET_READY``,
``TRAINING_STARTED``, ``TRAIN_*_COMPLETED``, ``EVALUATION_*``).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from . import classifiers, fermions, renyi, shadows, spt, surface_code
from . import data as data_lib
from .kernels import KernelRidge, RegressionKernel

logger = logging.getLogger(__name__)

SPLITS = {
    "calibration": {"calibration": "seed 999 points (disjoint from data seeds)"},
    "regression": {
        "train": "noisy simulated, nested N prefixes",
        "validation": "ED",
        "test": "ED",
        "ssh": "ED",
    },
    "spt_classification": {"train": "n_train per phase", "test": "rest, per instance"},
    "cluster_ising": {"train": "S2 z2z2 states (all)", "test": "S3 DMRG states"},
    "topological": {"all": "unsupervised kernel PCA on both classes"},
    "renyi": {"train": "noisy tomography", "test": "noiseless + U[-a,a] feature noise"},
    "timing_benchmark": {
        "spt": "E6 splits",
        "regression": "E1 seed split, 10,000 ED test",
    },
}
PREPROCESSING = {
    "calibration": "none",
    "regression": "particle-number post-selection + McWeeny purification (mitigated labels)",
    "spt_classification": "shadow vectors; local Pauli features standardized for baselines",
    "cluster_ising": "shadow vectors; PCA fitted on training kernel",
    "topological": "shadow vectors; virtual Haar product gates on topological/control data",
    "renyi": "MLE tomography (+MEM); Renyi-2 features",
    "timing_benchmark": "as in the timed evidence runs",
}
SELECTION = {
    "calibration": {
        "name": "abs(target metric - target)",
        "direction": "minimize",
        "split": "calibration",
        "checkpoint": "n/a",
    },
    "regression": {
        "name": "rmse",
        "direction": "minimize",
        "split": "validation",
        "checkpoint": "closed form",
    },
    "spt_classification": {
        "name": "loo_accuracy",
        "direction": "maximize",
        "split": "train (LOO)",
        "checkpoint": "closed form",
    },
    "cluster_ising": {
        "name": "loo_accuracy",
        "direction": "maximize",
        "split": "train (LOO)",
        "checkpoint": "closed form",
    },
    "topological": {
        "name": "pc1_auc (reported only; unsupervised, no selection)",
        "direction": "maximize",
        "split": "all",
        "checkpoint": "n/a",
    },
    "renyi": {
        "name": "loo_accuracy",
        "direction": "maximize",
        "split": "train (LOO)",
        "checkpoint": "closed form",
    },
    "timing_benchmark": {
        "name": "median wall-clock seconds (reported only; no selection)",
        "direction": "minimize",
        "split": "n/a",
        "checkpoint": "n/a",
    },
}


def _summary(values) -> dict:
    values = np.asarray(values, dtype=float)
    n = len(values)
    std = float(values.std(ddof=1)) if n > 1 else 0.0
    return {
        "mean": float(values.mean()),
        "std": std,
        "ci95_halfwidth": float(1.96 * std / np.sqrt(n)) if n > 1 else None,
        "n": n,
        "values": values.tolist(),
    }


# ======================================================================= calibration
def _bisect(
    metric,
    target: float,
    low: float,
    high: float,
    tolerance: float,
    max_steps: int = 30,
):
    """Bisection on a monotone decreasing/increasing ``metric(scale)``."""
    f_low, f_high = metric(low) - target, metric(high) - target
    if f_low * f_high > 0:
        raise ValueError(f"target {target} not bracketed by scales [{low}, {high}]")
    history = []
    for _ in range(max_steps):
        mid = 0.5 * (low + high)
        value = metric(mid)
        history.append((mid, value))
        if abs(value - target) <= tolerance:
            return mid, value, history
        if (value - target) * f_low > 0:
            low, f_low = mid, value - target
        else:
            high = mid
    return mid, value, history


def run_calibration(cfg: dict, run_dir: Path):
    cal = cfg["calibration"]
    family, target, tolerance = cal["family"], cal["target"], cal["tolerance"]
    grid = cal["grid"]
    if family == "regression":
        reg = cfg["data"]["regression"]
        rng_points = data_lib.rng_for(cal["seed"], "calibration")
        x_points = rng_points.uniform(0, 2, (cal["n_points"], fermions.N_MODES - 1))
        exact = fermions.exact_correlation_batch(x_points)

        def metric(scale: float) -> float:
            rng = data_lib.rng_for(cal["seed"], "shadows")
            noise = fermions.NoiseModel(scale=scale)
            raw = [
                fermions.measure_correlation(
                    x, noise, reg["shots"], reg["n_trajectories"], rng
                ).raw
                for x in x_points
            ]
            return float(fermions.correlation_rmse(np.array(raw), exact).mean())

        metric_name = "mean raw training-data RMSE vs ED"
    elif family == "regression_photonic":
        from . import photonic_merlin

        reg = cfg["data"]["regression"]
        rng_points = data_lib.rng_for(cal["seed"], "calibration")
        x_points = rng_points.uniform(0, 2, (cal["n_points"], fermions.N_MODES - 1))
        exact = fermions.exact_correlation_batch(x_points)

        def metric(angle_error: float) -> float:
            rng = data_lib.rng_for(cal["seed"], "shadows")
            raw = photonic_merlin.measure_correlation_batch(
                x_points, angle_error, reg["photonic"]["shots"], rng
            ).raw
            return float(fermions.correlation_rmse(raw, exact).mean())

        metric_name = "mean raw photonic training-data RMSE vs ED (angle error, rad)"
    elif family == "spt":
        metric, metric_name = (
            spt.raw_cluster_stabilizer,
            "mean raw cluster stabilizer <ZXZ>",
        )
    elif family == "topological":
        distance = cal["distance"]

        def metric(scale: float) -> float:
            return surface_code.raw_stabilizer_mean(distance, scale)

        metric_name = "mean raw |0_L> stabilizer"
    else:
        raise KeyError(f"unknown calibration family {family!r}")
    logger.info("DATASET_READY | calibration_family=%s | target=%.4f", family, target)
    logger.info("TRAINING_STARTED | kind=calibration_scan | grid=%s", grid)
    curve = []
    for index, scale in enumerate(grid, start=1):
        value = metric(scale)
        curve.append({"scale": scale, "value": value})
        logger.info(
            "TRAIN_SCAN_COMPLETED | step=%d/%d | scale=%.3f | value=%.5f",
            index,
            len(grid),
            scale,
            value,
        )
    bracket = None
    for left, right in zip(curve[:-1], curve[1:], strict=True):
        if (left["value"] - target) * (right["value"] - target) <= 0:
            bracket = (left["scale"], right["scale"])
            break
    if bracket is None:
        raise ValueError(f"calibration target {target} outside the scanned range")
    logger.info("EVALUATION_STARTED | split=calibration | bracket=%s", bracket)
    scale, value, history = _bisect(metric, target, *bracket, tolerance)
    logger.info(
        "EVALUATION_COMPLETED | split=calibration | scale=%.4f | value=%.5f | target=%.4f",
        scale,
        value,
        target,
    )
    return (
        {
            "family": family,
            "metric": metric_name,
            "target": target,
            "tolerance": tolerance,
            "calibrated_scale": scale,
            "calibrated_value": value,
            "within_tolerance": bool(abs(value - target) <= tolerance),
            "curve": curve,
            "bisection": [{"scale": s, "value": v} for s, v in history],
        },
        {"family": family, "seed": cal.get("seed")},
    )


# ======================================================================== regression
def _fit_and_score(kernel_name, kernel_params, ridge, x_train, y_train, x_eval, y_eval):
    model = KernelRidge(RegressionKernel(kernel_name, kernel_params), ridge).fit(
        x_train, y_train
    )
    pred = model.predict(x_eval)
    return model, pred, fermions.correlation_rmse(pred, y_eval)


def _kernel_variants(cfg: dict) -> list[tuple[str, str, dict]]:
    variants = []
    for name in cfg["model"]["kernels"]:
        if name == "ntk":
            for depth in cfg["model"]["ntk_depths"]:
                params = {
                    "depth": depth,
                    "w_std": cfg["model"]["ntk_w_std"],
                    "b_std": cfg["model"]["ntk_b_std"],
                }
                variants.append(("ntk", f"ntk_depth{depth}", params))
        else:
            variants.append((name, name, {}))
    return variants


def _select(kernel_name, kernel_params, ridges, x_train, y_train, x_val, y_val):
    scores = {}
    for ridge in ridges:
        _, _, rmse = _fit_and_score(
            kernel_name, kernel_params, ridge, x_train, y_train, x_val, y_val
        )
        scores[ridge] = float(rmse.mean())
    best = min(scores, key=scores.get)
    return best, scores


def run_regression(cfg: dict, run_dir: Path):
    model_cfg = cfg["model"]
    ridges = model_cfg["ridge_grid"]
    analyses = cfg["analyses"]
    sources = cfg["label_sources"]
    n_grid = model_cfg["n_train_grid"]
    per_seed, identities = [], []
    datasets = {}
    for seed in cfg["seeds"]:
        arrays, identity = data_lib.regression_dataset(cfg, seed)
        datasets[seed] = arrays
        identities.append(identity)
        logger.info(
            "DATA_SEED_BUILT | seed=%d | n_train=%d | n_val=%d | n_test=%d | mean_postselection=%.3f",
            seed,
            len(arrays["x_train"]),
            len(arrays["x_validation"]),
            len(arrays["x_test"]),
            arrays["postselection_rate"].mean(),
        )
    logger.info("DATASET_READY | seeds=%s", cfg["seeds"])
    logger.info(
        "TRAINING_STARTED | kind=kernel_ridge | kernels=%s | sources=%s | n_grid=%s | analyses=%s",
        model_cfg["kernels"],
        sources,
        n_grid,
        analyses,
    )
    for seed in cfg["seeds"]:
        arrays = datasets[seed]
        x_tr, x_val, x_te = arrays["x_train"], arrays["x_validation"], arrays["x_test"]
        y_val, y_te = arrays["c_validation"], arrays["c_test"]
        seed_metrics = {
            "seed": seed,
            "training_data_rmse": {
                "raw": float(
                    fermions.correlation_rmse(
                        arrays["c_train_raw"], arrays["c_train_exact"]
                    ).mean()
                ),
                "mitigated": float(
                    fermions.correlation_rmse(
                        arrays["c_train_mitigated"], arrays["c_train_exact"]
                    ).mean()
                ),
            },
            "postselection_rate": float(arrays["postselection_rate"].mean()),
        }
        floor = np.broadcast_to(arrays["c_train_mitigated"].mean(axis=0), y_te.shape)
        seed_metrics["mean_predictor_test_rmse"] = float(
            fermions.correlation_rmse(floor, y_te).mean()
        )
        selected: dict = {}
        if "learning_curve" in analyses:
            curve = {}
            for source in sources:
                y_all = arrays[f"c_train_{source}"]
                for kernel_name, label, params in _kernel_variants(cfg):
                    for n_train in n_grid:
                        ridge, val_scores = _select(
                            kernel_name,
                            params,
                            ridges,
                            x_tr[:n_train],
                            y_all[:n_train],
                            x_val,
                            y_val,
                        )
                        _, pred, rmse = _fit_and_score(
                            kernel_name,
                            params,
                            ridge,
                            x_tr[:n_train],
                            y_all[:n_train],
                            x_te,
                            y_te,
                        )
                        purified = (
                            np.array([fermions.mcweeny_purify(p) for p in pred])
                            if cfg.get("purify_predictions")
                            else None
                        )
                        entry = {
                            "ridge": ridge,
                            "validation_rmse": val_scores[ridge],
                            "test_rmse_mean": float(rmse.mean()),
                            "test_rmse_std": float(rmse.std()),
                            "test_rmse_offdiag_mean": float(
                                _offdiag_rmse(pred, y_te).mean()
                            ),
                        }
                        if purified is not None:
                            entry["test_rmse_purified_mean"] = float(
                                fermions.correlation_rmse(purified, y_te).mean()
                            )
                        curve.setdefault(source, {}).setdefault(label, {})[n_train] = (
                            entry
                        )
                        logger.info(
                            "TRAIN_FIT_COMPLETED | seed=%d | source=%s | kernel=%s | n=%d | ridge=%g | val_rmse=%.5f | test_rmse=%.5f",
                            seed,
                            source,
                            label,
                            n_train,
                            ridge,
                            val_scores[ridge],
                            rmse.mean(),
                        )
                        if n_train == max(n_grid):
                            selected[(source, label)] = (kernel_name, params, ridge)
            seed_metrics["learning_curve"] = curve
        if "lambda_sweep" in analyses:
            sweep = {}
            n_max = max(n_grid)
            for kernel_name, label, params in _kernel_variants(cfg):
                for ridge in ridges:
                    _, _, val_rmse = _fit_and_score(
                        kernel_name,
                        params,
                        ridge,
                        x_tr[:n_max],
                        arrays["c_train_mitigated"][:n_max],
                        x_val,
                        y_val,
                    )
                    _, _, te_rmse = _fit_and_score(
                        kernel_name,
                        params,
                        ridge,
                        x_tr[:n_max],
                        arrays["c_train_mitigated"][:n_max],
                        x_te,
                        y_te,
                    )
                    sweep.setdefault(label, {})[ridge] = {
                        "validation_rmse": float(val_rmse.mean()),
                        "test_rmse": float(te_rmse.mean()),
                    }
                    logger.info(
                        "TRAIN_SWEEP_COMPLETED | seed=%d | kernel=%s | ridge=%g | val_rmse=%.5f | test_rmse=%.5f",
                        seed,
                        label,
                        ridge,
                        val_rmse.mean(),
                        te_rmse.mean(),
                    )
            seed_metrics["lambda_sweep"] = sweep
        if "ssh_transfer" in analyses:
            logger.info("EVALUATION_STARTED | seed=%d | split=ssh", seed)
            n_max = max(n_grid)
            ssh = {
                "inter": cfg["data"]["regression"]["ssh_inter"],
                "edge_exact": arrays["c_ssh"][:, 0, -1].tolist(),
            }
            for source in sources:
                y_all = arrays[f"c_train_{source}"]
                for kernel_name, label, params in _kernel_variants(cfg):
                    ridge = selected.get((source, label), (None, None, None))[2]
                    if ridge is None:
                        ridge, _ = _select(
                            kernel_name,
                            params,
                            ridges,
                            x_tr[:n_max],
                            y_all[:n_max],
                            x_val,
                            y_val,
                        )
                    _, pred, rmse = _fit_and_score(
                        kernel_name,
                        params,
                        ridge,
                        x_tr[:n_max],
                        y_all[:n_max],
                        arrays["x_ssh"],
                        arrays["c_ssh"],
                    )
                    ssh.setdefault(source, {})[label] = {
                        "rmse": rmse.tolist(),
                        "edge_predicted": pred[:, 0, -1].tolist(),
                        "ridge": ridge,
                    }
                    logger.info(
                        "TRAIN_FIT_COMPLETED | seed=%d | source=%s | kernel=%s | n=%d | ridge=%g | ssh_rmse_mean=%.5f",
                        seed,
                        source,
                        label,
                        n_max,
                        ridge,
                        rmse.mean(),
                    )
            seed_metrics["ssh_transfer"] = ssh
            logger.info("EVALUATION_COMPLETED | seed=%d | split=ssh", seed)
        logger.info(
            "EVALUATION_COMPLETED | seed=%d | split=test | mean_predictor_rmse=%.5f | raw_train_rmse=%.5f | mitigated_train_rmse=%.5f",
            seed,
            seed_metrics["mean_predictor_test_rmse"],
            seed_metrics["training_data_rmse"]["raw"],
            seed_metrics["training_data_rmse"]["mitigated"],
        )
        per_seed.append(seed_metrics)
    return {
        "per_seed": per_seed,
        "aggregate": _aggregate_regression(per_seed),
    }, identities


def _offdiag_rmse(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    mask = ~np.eye(pred.shape[-1], dtype=bool)
    return np.sqrt(np.mean((pred - target)[:, mask] ** 2, axis=-1))


def _aggregate_regression(per_seed: list[dict]) -> dict:
    agg = {
        "training_data_rmse_raw": _summary(
            [s["training_data_rmse"]["raw"] for s in per_seed]
        ),
        "training_data_rmse_mitigated": _summary(
            [s["training_data_rmse"]["mitigated"] for s in per_seed]
        ),
        "mean_predictor_test_rmse": _summary(
            [s["mean_predictor_test_rmse"] for s in per_seed]
        ),
    }
    if "learning_curve" in per_seed[0]:
        curve = {}
        for source, kernels in per_seed[0]["learning_curve"].items():
            for label, by_n in kernels.items():
                for n_train in by_n:
                    values = [
                        s["learning_curve"][source][label][n_train]["test_rmse_mean"]
                        for s in per_seed
                    ]
                    curve.setdefault(source, {}).setdefault(label, {})[n_train] = (
                        _summary(values)
                    )
        agg["learning_curve_test_rmse"] = curve
    return agg


# ==================================================================== classification
def _vectors(bits: np.ndarray, unitaries: np.ndarray) -> list[np.ndarray]:
    return [
        shadows.snapshot_vectors(b, u) for b, u in zip(bits, unitaries, strict=True)
    ]


def _split_indices(labels: np.ndarray, n_train: int, rng: np.random.Generator):
    train = []
    for label in (1, 0):
        members = np.flatnonzero(labels == label)
        train.extend(rng.permutation(members)[:n_train])
    train = np.array(sorted(train))
    test = np.setdiff1d(np.arange(len(labels)), train)
    return train, test


def _shadow_classify(
    gram, labels, train, test, normalized: bool, pca_mode: str
) -> dict:
    diag = np.diag(gram)
    kernel = classifiers.normalize_gram(gram, diag, diag) if normalized else gram
    clf = classifiers.ShadowKernelClassifier(pca_mode=pca_mode)
    result = clf.fit_predict(
        kernel[np.ix_(train, train)],
        kernel[np.ix_(test, train)],
        kernel[np.ix_(test, test)],
        labels[train],
    )
    return {
        "error": classifiers.classification_error(
            result["test_predictions"], labels[test]
        ),
        "svm_C": result["svm_C"],
        "svm_gamma": result["svm_gamma"],
        "loo_accuracy": result["loo_accuracy"],
        "train_projection": result["train_projection"],
        "test_projection": result["test_projection"],
    }


def _sop_threshold(sop_scores, labels, train, test) -> dict:
    """Best (length, threshold) on train for the position-averaged noisy SOP."""
    best = None
    for length_index in range(sop_scores.shape[1]):
        scores = sop_scores[:, length_index]
        fit = classifiers.threshold_classifier(
            scores[train], labels[train], scores[test]
        )
        train_pred = (fit["sign"] * (scores[train] - fit["threshold"]) > 0).astype(int)
        accuracy = np.mean(train_pred == labels[train])
        if best is None or accuracy > best[0]:
            best = (accuracy, length_index, fit)
    _, length_index, fit = best
    return {
        "error": classifiers.classification_error(
            fit["test_predictions"], labels[test]
        ),
        "length_index": int(length_index),
    }


def run_spt_classification(cfg: dict, run_dir: Path):
    model = cfg["model"]
    n_train = cfg["n_train_per_phase"]
    variants = cfg["kernel_variants"]
    results, identities, sop_summary = {}, [], {}
    datasets = {}
    for case in cfg["cases"]:
        for instance in cfg["seeds"]:
            arrays, identity = data_lib.spt_dataset(cfg, case, instance)
            datasets[(case, instance)] = arrays
            identities.append(identity)
            logger.info(
                "DATA_SEED_BUILT | case=%s | instance=%d | states=%d | snapshots=%d",
                case,
                instance,
                len(arrays["labels"]),
                arrays["bits"].shape[1],
            )
    logger.info("DATASET_READY | cases=%s | instances=%s", cfg["cases"], cfg["seeds"])
    logger.info(
        "TRAINING_STARTED | kind=shadow_kernel_pca_svm | cases=%s | instances=%s | variants=%s",
        cfg["cases"],
        cfg["seeds"],
        variants,
    )
    for case in cfg["cases"]:
        case_results = []
        sop_pool = {1: [], 0: []}
        for instance in cfg["seeds"]:
            arrays = datasets[(case, instance)]
            labels = arrays["labels"]
            train, test = _split_indices(
                labels, n_train, data_lib.rng_for(instance, "validation")
            )
            gram = shadows.shadow_gram(
                _vectors(arrays["bits"], arrays["unitaries"]),
                None,
                model["tau"],
                model["gamma"],
            )
            entry = {"instance": instance}
            for variant in variants:
                out = _shadow_classify(
                    gram,
                    labels,
                    train,
                    test,
                    variant["normalized"],
                    variant["pca_mode"],
                )
                entry[variant["name"]] = {
                    k: v for k, v in out.items() if not k.endswith("projection")
                }
                if variant["name"] == variants[0]["name"]:
                    entry["projection"] = {
                        "train": out["train_projection"],
                        "test": out["test_projection"],
                        "train_labels": labels[train],
                        "test_labels": labels[test],
                    }
            periodic = True
            features = np.stack(
                [
                    shadows.local_pauli_features(b, u, periodic)
                    for b, u in zip(arrays["bits"], arrays["unitaries"], strict=True)
                ]
            )
            for kernel in ("linear", "rbf"):
                fit = classifiers.feature_svm(
                    features[train], labels[train], features[test], kernel
                )
                entry[f"pauli_{kernel}"] = {
                    "error": classifiers.classification_error(
                        fit["test_predictions"], labels[test]
                    ),
                    "svm_C": fit["svm_C"],
                }
            sop_scores = arrays["string_order"].mean(axis=2)
            entry["sop_threshold"] = _sop_threshold(sop_scores, labels, train, test)
            for label in (1, 0):
                sop_pool[label].append(arrays["string_order"][labels == label])
            case_results.append(entry)
            logger.info(
                "TRAIN_INSTANCE_COMPLETED | case=%s | instance=%d | %s",
                case,
                instance,
                " | ".join(
                    f"{v['name']}_err={entry[v['name']]['error']:.3f}" for v in variants
                )
                + f" | pauli_linear_err={entry['pauli_linear']['error']:.3f} | sop_err={entry['sop_threshold']['error']:.3f}",
            )
        results[case] = case_results
        rng = data_lib.rng_for(0, "sop")
        lengths = arrays["sop_lengths"]
        sop_summary[case] = {"lengths": lengths}
        for label, name in ((1, "spt"), (0, "trivial")):
            pool = np.concatenate(sop_pool[label])  # (states, lengths, positions)
            stats = []
            for li in range(len(lengths)):
                values = pool[:, li, :].reshape(-1)
                sample = rng.choice(
                    values, size=min(cfg["sop_samples"], len(values)), replace=False
                )
                stats.append({"mean": float(sample.mean()), "std": float(sample.std())})
            sop_summary[case][name] = stats
    logger.info("EVALUATION_STARTED | split=test | cases=%s", cfg["cases"])
    aggregate = {}
    for case, entries in results.items():
        names = [v["name"] for v in variants] + [
            "pauli_linear",
            "pauli_rbf",
            "sop_threshold",
        ]
        aggregate[case] = {
            name: _summary([e[name]["error"] for e in entries]) for name in names
        }
        logger.info(
            "EVALUATION_COMPLETED | split=test | case=%s | %s",
            case,
            " | ".join(
                f"{n}={aggregate[case][n]['mean']:.3f}+-{aggregate[case][n]['std']:.3f}"
                for n in names
            ),
        )
    return {
        "per_instance": results,
        "aggregate_error": aggregate,
        "string_order": sop_summary,
    }, identities


def run_cluster_ising(cfg: dict, run_dir: Path):
    model = cfg["model"]
    ci_cfg = cfg["data"]["cluster_ising"]
    states_arrays, ci_identity = data_lib.cluster_ising_states(
        cfg, cfg["cluster_ising_seed"]
    )
    n_states = len(states_arrays["labels"])
    states = data_lib.unpack_mps_states(states_arrays, n_states, ci_cfg["n_sites"])
    test_labels = states_arrays["labels"]
    identities = [ci_identity]
    train_sets = {}
    for repeat in cfg["seeds"]:
        train_sets[repeat], identity = data_lib.spt_dataset(cfg, "z2z2", repeat)
        identities.append(identity)
    logger.info(
        "DATASET_READY | cluster_ising_states=%d | spt=%d | train_repeats=%s",
        n_states,
        int(test_labels.sum()),
        cfg["seeds"],
    )
    variant = cfg["kernel_variant"]
    repeats = []
    logger.info(
        "TRAINING_STARTED | kind=shadow_kernel_pca_svm | train=S2 z2z2 | repeats=%s",
        cfg["seeds"],
    )
    for repeat in cfg["seeds"]:
        train_arrays = train_sets[repeat]
        train_labels = train_arrays["labels"]
        rng = data_lib.rng_for(repeat, "shadows")
        test_shadows = [
            shadows.mps_shadow(
                t, ci_cfg["n_snapshots"], shadows.MeasurementNoise(), rng
            )
            for t in states
        ]
        train_vectors = _vectors(train_arrays["bits"], train_arrays["unitaries"])
        test_vectors = [shadows.snapshot_vectors(b, u) for b, u in test_shadows]
        gram_train = shadows.shadow_gram(
            train_vectors, None, model["tau"], model["gamma"]
        )
        gram_cross = shadows.shadow_gram(
            test_vectors, train_vectors, model["tau"], model["gamma"]
        )
        test_diag = np.array(
            [
                shadows.shadow_kernel(
                    v, v, model["tau"], model["gamma"], same_state=True
                )
                for v in test_vectors
            ]
        )
        train_diag = np.diag(gram_train)
        if variant["normalized"]:
            gram_train_used = classifiers.normalize_gram(
                gram_train, train_diag, train_diag
            )
            gram_cross_used = classifiers.normalize_gram(
                gram_cross, test_diag, train_diag
            )
        else:
            gram_train_used, gram_cross_used = gram_train, gram_cross
        clf = classifiers.ShadowKernelClassifier(pca_mode="inductive")
        result = clf.fit_predict(
            gram_train_used, gram_cross_used, np.eye(n_states), train_labels
        )
        success = 1 - classifiers.classification_error(
            result["test_predictions"], test_labels
        )
        train_features = np.stack(
            [
                shadows.local_pauli_features(b, u, False)
                for b, u in zip(
                    train_arrays["bits"], train_arrays["unitaries"], strict=True
                )
            ]
        )
        test_features = np.stack(
            [shadows.local_pauli_features(b, u, False) for b, u in test_shadows]
        )
        pauli = classifiers.feature_svm(
            train_features, train_labels, test_features, "linear"
        )
        repeats.append(
            {
                "repeat": repeat,
                "shadow_success": success,
                "n_correct": int(round(success * n_states)),
                "pauli_linear_success": 1
                - classifiers.classification_error(
                    pauli["test_predictions"], test_labels
                ),
                "predictions": result["test_predictions"],
                "test_projection": result["test_projection"],
            }
        )
        logger.info(
            "TRAIN_REPEAT_COMPLETED | repeat=%d | shadow_success=%.3f | correct=%d/%d | pauli_linear_success=%.3f",
            repeat,
            success,
            repeats[-1]["n_correct"],
            n_states,
            repeats[-1]["pauli_linear_success"],
        )
    logger.info("EVALUATION_STARTED | split=cluster_ising_test")
    aggregate = {
        "shadow_success": _summary([r["shadow_success"] for r in repeats]),
        "pauli_linear_success": _summary([r["pauli_linear_success"] for r in repeats]),
    }
    logger.info(
        "EVALUATION_COMPLETED | split=cluster_ising_test | shadow_success=%.3f+-%.3f | pauli_linear_success=%.3f+-%.3f",
        aggregate["shadow_success"]["mean"],
        aggregate["shadow_success"]["std"],
        aggregate["pauli_linear_success"]["mean"],
        aggregate["pauli_linear_success"]["std"],
    )
    return {
        "points": states_arrays["points"],
        "labels": test_labels,
        "string_order": states_arrays["string_order"],
        "per_repeat": repeats,
        "aggregate": aggregate,
    }, identities


def run_topological(cfg: dict, run_dir: Path):
    model = cfg["model"]
    depths = cfg["data"]["topological"]["depths"]
    per_seed, identities = [], []
    datasets = {}
    for seed in cfg["seeds"]:
        datasets[seed], identity = data_lib.topological_dataset(cfg, seed)
        identities.append(identity)
        logger.info(
            "DATA_SEED_BUILT | seed=%d | groups=%s",
            seed,
            sorted(k for k in datasets[seed] if k.endswith("_bits")),
        )
    logger.info("DATASET_READY | seeds=%s", cfg["seeds"])
    logger.info(
        "TRAINING_STARTED | kind=unsupervised_kernel_pca | depths=%s | seeds=%s",
        depths,
        cfg["seeds"],
    )
    for seed in cfg["seeds"]:
        arrays = datasets[seed]
        groups = ["topological", "control"] + [f"trivial_d{d}" for d in depths]
        vectors = {
            g: _vectors(arrays[f"{g}_bits"], arrays[f"{g}_unitaries"]) for g in groups
        }
        flat = [v for g in groups for v in vectors[g]]
        offsets = np.cumsum([0] + [len(vectors[g]) for g in groups])
        gram = shadows.shadow_gram(flat, None, model["tau"], model["gamma"])
        index = {g: np.arange(offsets[i], offsets[i + 1]) for i, g in enumerate(groups)}
        seed_metrics = {"seed": seed}
        for positive in ("topological", "control"):
            for depth in depths:
                members = np.concatenate([index[positive], index[f"trivial_d{depth}"]])
                labels = np.concatenate(
                    [
                        np.ones(len(index[positive])),
                        np.zeros(len(index[f"trivial_d{depth}"])),
                    ]
                )
                for variant in cfg["kernel_variants"]:
                    sub = gram[np.ix_(members, members)]
                    if variant["normalized"]:
                        diag = np.diag(sub)
                        sub = classifiers.normalize_gram(sub, diag, diag)
                    from sklearn.decomposition import KernelPCA

                    pc1 = KernelPCA(n_components=1, kernel="precomputed").fit_transform(
                        sub
                    )[:, 0]
                    sep = classifiers.separation_metrics(pc1, labels)
                    seed_metrics.setdefault(positive, {}).setdefault(
                        variant["name"], {}
                    )[depth] = {**sep, "pc1": pc1, "labels": labels}
                logger.info(
                    "TRAIN_DEPTH_COMPLETED | seed=%d | positive=%s | depth=%d | %s",
                    seed,
                    positive,
                    depth,
                    " | ".join(
                        f"{v['name']}_auc={seed_metrics[positive][v['name']][depth]['auc']:.3f}"
                        for v in cfg["kernel_variants"]
                    ),
                )
        per_seed.append(seed_metrics)
    logger.info("EVALUATION_STARTED | split=all")
    aggregate = {}
    for positive in ("topological", "control"):
        for variant in cfg["kernel_variants"]:
            for depth in depths:
                aggregate.setdefault(positive, {}).setdefault(variant["name"], {})[
                    depth
                ] = {
                    "auc": _summary(
                        [s[positive][variant["name"]][depth]["auc"] for s in per_seed]
                    ),
                    "best_threshold_error": _summary(
                        [
                            s[positive][variant["name"]][depth]["best_threshold_error"]
                            for s in per_seed
                        ]
                    ),
                }
    primary = cfg["kernel_variants"][0]["name"]
    logger.info(
        "EVALUATION_COMPLETED | split=all | topological_auc_by_depth=%s | control_auc_by_depth=%s",
        {
            d: round(aggregate["topological"][primary][d]["auc"]["mean"], 3)
            for d in depths
        },
        {d: round(aggregate["control"][primary][d]["auc"]["mean"], 3) for d in depths},
    )
    return {"per_seed": per_seed, "aggregate": aggregate}, identities


def run_renyi(cfg: dict, run_dir: Path):
    per_seed, identities = [], []
    datasets = {}
    for seed in cfg["seeds"]:
        datasets[seed], identity = data_lib.renyi_dataset(cfg, seed)
        identities.append(identity)
        logger.info(
            "DATA_SEED_BUILT | seed=%d | test_sets=%d",
            seed,
            len(datasets[seed]["test_features"]),
        )
    logger.info("DATASET_READY | seeds=%s", cfg["seeds"])
    logger.info("TRAINING_STARTED | kind=linear_svm_renyi2 | seeds=%s", cfg["seeds"])
    for seed in cfg["seeds"]:
        arrays = datasets[seed]
        test_x, test_y = arrays["test_features"], arrays["test_labels"]
        seed_metrics = {"seed": seed}
        for variant in ("raw", "mem", "exact"):
            x = np.concatenate(
                [
                    arrays[f"train_topological_{variant}"],
                    arrays[f"train_trivial_{variant}"],
                ]
            )
            y = np.concatenate(
                [
                    np.ones(len(arrays[f"train_topological_{variant}"])),
                    np.zeros(len(arrays[f"train_trivial_{variant}"])),
                ]
            ).astype(int)
            model, c_value, loo = classifiers.select_svm(x, y, "linear", scale=False)
            errors = [
                classifiers.classification_error(model.predict(tx), ty)
                for tx, ty in zip(test_x, test_y, strict=True)
            ]
            svc = model[-1]
            seed_metrics[f"ml_{variant}"] = {
                "error": _summary(errors),
                "svm_C": c_value,
                "loo_accuracy": loo,
                "weights": svc.coef_[0],
                "intercept": float(svc.intercept_[0]),
            }
            logger.info(
                "TRAIN_VARIANT_COMPLETED | seed=%d | variant=%s | C=%g | loo=%.3f | test_error=%.4f",
                seed,
                variant,
                c_value,
                loo,
                np.mean(errors),
            )
        tee = [
            classifiers.classification_error(
                (tx @ renyi.W_TEE + renyi.W0_TEE < 0).astype(int), ty
            )
            for tx, ty in zip(test_x, test_y, strict=True)
        ]
        paper_ml = [
            classifiers.classification_error(
                (tx @ renyi.W_ML + renyi.W0_ML > 0).astype(int), ty
            )
            for tx, ty in zip(test_x, test_y, strict=True)
        ]
        seed_metrics["tee_paper_weights"] = {"error": _summary(tee)}
        seed_metrics["ml_paper_weights"] = {"error": _summary(paper_ml)}
        logger.info(
            "EVALUATION_COMPLETED | seed=%d | split=test | tee_error=%.4f | paper_ml_error=%.4f",
            seed,
            np.mean(tee),
            np.mean(paper_ml),
        )
        per_seed.append(seed_metrics)
    aggregate = {
        key: _summary([s[key]["error"]["mean"] for s in per_seed])
        for key in (
            "ml_raw",
            "ml_mem",
            "ml_exact",
            "tee_paper_weights",
            "ml_paper_weights",
        )
    }
    return {"per_seed": per_seed, "aggregate_error": aggregate}, identities


# ================================================================ timing benchmark
def _median_seconds(function, repeats: int) -> float:
    import time

    durations = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        durations.append(time.perf_counter() - start)
    return float(np.median(durations))


def run_timing_benchmark(cfg: dict, run_dir: Path):
    """Phase 05 wall-clock benchmark of every compared system on cached evidence data.

    Each system is timed through the same code path as its evidence run (median of
    ``repeats`` single-process repetitions, no concurrent jobs). Classification
    timings cover kernel/feature construction plus model selection and prediction
    for one instance. SOP timings exclude computing the string-order values,
    which come from the exact MPS in data generation, not from shadows.
    """
    bench = cfg["timing"]
    repeats = bench["repeats"]
    spt_data = {
        (case, instance): data_lib.spt_dataset(cfg, case, instance)
        for case in bench["cases"]
        for instance in bench["instances"]
    }
    regression, _ = data_lib.regression_dataset(cfg, bench["regression_seed"])
    logger.info(
        "DATASET_READY | spt=%s x %s | regression_seed=%d",
        bench["cases"],
        bench["instances"],
        bench["regression_seed"],
    )
    logger.info("TRAINING_STARTED | kind=timing_benchmark | repeats=%d", repeats)
    model = cfg["model"]
    timings: dict = {"classification": {}, "regression": {}, "data_generation": {}}
    for (case, instance), (arrays, _) in spt_data.items():
        labels = arrays["labels"]
        train, test = _split_indices(
            labels, cfg["n_train_per_phase"], data_lib.rng_for(instance, "validation")
        )

        def shadow_system(arrays=arrays, labels=labels, train=train, test=test):
            gram = shadows.shadow_gram(
                _vectors(arrays["bits"], arrays["unitaries"]),
                None,
                model["tau"],
                model["gamma"],
            )
            _shadow_classify(gram, labels, train, test, True, "inductive")

        def pauli_system(kernel, arrays=arrays, labels=labels, train=train, test=test):
            features = np.stack(
                [
                    shadows.local_pauli_features(b, u, True)
                    for b, u in zip(arrays["bits"], arrays["unitaries"], strict=True)
                ]
            )
            classifiers.feature_svm(
                features[train], labels[train], features[test], kernel
            )

        def sop_system(arrays=arrays, labels=labels, train=train, test=test):
            _sop_threshold(arrays["string_order"].mean(axis=2), labels, train, test)

        systems = {
            "shadow_kernel_pca_svm": shadow_system,
            "pauli_linear_svm": lambda: pauli_system("linear"),
            "pauli_rbf_svm": lambda: pauli_system("rbf"),
            "sop_threshold": sop_system,
        }
        for name, function in systems.items():
            seconds = _median_seconds(function, repeats)
            timings["classification"].setdefault(case, {}).setdefault(name, []).append(
                seconds
            )
            logger.info(
                "TRAIN_TIMING_COMPLETED | task=spt | case=%s | instance=%d | system=%s | seconds=%.4f",
                case,
                instance,
                name,
                seconds,
            )
    n_train = bench["regression_n_train"]
    x_train = regression["x_train"][:n_train]
    y_train = regression["c_train_mitigated"][:n_train]
    for kernel_name, label, params in _kernel_variants(cfg):
        seconds = _median_seconds(
            lambda kernel_name=kernel_name, params=params: _fit_and_score(
                kernel_name,
                params,
                bench["regression_ridge"],
                x_train,
                y_train,
                regression["x_test"],
                regression["c_test"],
            ),
            repeats,
        )
        timings["regression"][label] = seconds
        logger.info(
            "TRAIN_TIMING_COMPLETED | task=krr | kernel=%s | n_train=%d | n_test=%d | seconds=%.4f",
            label,
            n_train,
            len(regression["x_test"]),
            seconds,
        )
    from . import photonic_merlin

    gen = cfg["data"]["regression"]
    x_points = data_lib.rng_for(0, "timing").uniform(
        0, 2, (bench["data_points"], fermions.N_MODES - 1)
    )
    noise = fermions.NoiseModel(scale=gen["noise_scale"])
    rng = data_lib.rng_for(1, "timing")
    generators = {
        "qubit_noise_model": lambda: [
            fermions.measure_correlation(
                x, noise, gen["shots"], gen["n_trajectories"], rng
            )
            for x in x_points
        ],
        "photonic_merlin": lambda: photonic_merlin.measure_correlation_batch(
            x_points, bench["photonic_angle_error"], gen["shots"], rng
        ),
    }
    for name, function in generators.items():
        seconds = _median_seconds(function, 1) / len(x_points)
        timings["data_generation"][name] = seconds
        logger.info(
            "TRAIN_TIMING_COMPLETED | task=data_generation | platform=%s | seconds_per_point=%.4f",
            name,
            seconds,
        )
    summary = {
        case: {name: _summary(values) for name, values in systems_.items()}
        for case, systems_ in timings["classification"].items()
    }
    logger.info(
        "EVALUATION_COMPLETED | split=timing | classification_cases=%s | krr_kernels=%s",
        list(summary),
        list(timings["regression"]),
    )
    import platform

    return {
        "hardware": {
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "note": "single process; no other jobs launched during the run",
        },
        "repeats": repeats,
        "classification_seconds": summary,
        "regression_seconds": timings["regression"],
        "data_generation_seconds_per_point": timings["data_generation"],
    }, [{"name": "timing_benchmark", "uses": "cached E1 seed and E6 instances"}]
