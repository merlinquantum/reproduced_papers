"""Experiments E1-E11 (LOG.md, Experiment Inventory).

Each ``run_eX(params, seed, device)`` returns ``(summary, records)``:
``summary`` goes into ``metrics.json`` and ``records`` (one dict per draw or fit)
into ``records.json``. Analytic reference values from the paper are stored
next to the measured ones; pass/fail verdicts are drawn in Phase 3 under the
pass rules fixed in LOG.md (Fair Baseline Plan).

Every required parameter is read with ``params[key]`` so that a missing key
fails clearly (AGENTS.md).
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict

import numpy as np
import scipy.linalg
import torch

from . import analysis, data, linear_models, quantum, vqc
from .seeding import stream

logger = logging.getLogger(__name__)


def _group(records, keys):
    groups = defaultdict(list)
    for record in records:
        groups[tuple(record[k] for k in keys)].append(record)
    return groups


def _wilson(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    phat = successes / n
    centre = (phat + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def _feature_second_moments(p: int, include_constant: bool) -> np.ndarray:
    """E_x[phi_j(x)^2] for uniform x: 1/(2p) for cos/sin features, 1/p for the constant."""
    moments = np.full(2 * p, 1.0 / (2 * p))
    if include_constant:
        moments = np.concatenate([[1.0 / p], moments])
    return moments


def _l2_mu_distance(delta: np.ndarray, p: int, include_constant: bool) -> float:
    """||delta^T phi||_mu for uniform x: the features are orthogonal in L2(mu)."""
    return float(
        np.sqrt(np.sum(delta**2 * _feature_second_moments(p, include_constant)))
    )


# ---------------------------------------------------------------------------
# E1 (Thm. 7): GD / momentum / Adam / KRR converge to beta_MNLS?
# ---------------------------------------------------------------------------


def run_e1(params: dict, seed: int, device: str):
    records = []
    logger.info("TRAINING_STARTED | experiment=e1 | methods=%s", params["methods"])
    for point in params["grid"]:
        M, p = point["M"], point["p"]
        for rep in range(params["repetitions"]):
            data_cfg = {
                "d": 1,
                "p": p,
                "M": M,
                "n_test": 0,
                "target": params["target"],
                "sparsity": params.get("sparsity"),
                "include_constant": False,
            }
            dataset = data.generate_fourier_dataset(data_cfg, seed, ("e1", M, p, rep))
            Phi, y = dataset["Phi_train"], dataset["y_train"]
            beta_mnls = linear_models.mnls_weights(Phi, y)
            rows = linear_models.row_space_basis(Phi)
            eig = np.linalg.eigvalsh(Phi @ Phi.T)
            base = {
                "M": M,
                "p": p,
                "n_features": Phi.shape[1],
                "repetition": rep,
                "lambda_min_K": float(eig[0]),
                "lambda_max_K": float(eig[-1]),
                "labels": data.describe_labels(y),
            }
            beta_krr = linear_models.kernel_ridge_weights(Phi, y, 0.0)
            records.append(
                {
                    **base,
                    "method": "krr_ridge0",
                    "steps": 0,
                    "converged": True,
                    "train_mse": float(np.mean((Phi @ beta_krr - y) ** 2)),
                    **linear_models.weight_diagnostics(beta_krr, beta_mnls, rows),
                }
            )
            lambda_max = float(eig[-1])
            for method in params["methods"]:
                lr = (
                    params["adam_lr"]
                    if method == "adam"
                    else params["lr_times_inv_lambda_max"] / lambda_max
                )
                fit = linear_models.iterative_least_squares(
                    Phi,
                    y,
                    method,
                    lr,
                    params["max_steps"],
                    params["tol"],
                    np.zeros(Phi.shape[1]),
                    momentum=params["momentum"],
                    checkpoint_every=params["checkpoint_every"],
                    beta_reference=beta_mnls,
                    label=f"M={M} p={p} rep={rep}",
                )
                records.append(
                    {
                        **base,
                        "method": method,
                        "lr": lr,
                        "steps": fit["steps"],
                        "converged": fit["converged"],
                        "train_mse": fit["train_mse"],
                        "history": fit["history"],
                        **linear_models.weight_diagnostics(
                            fit["beta"], beta_mnls, rows
                        ),
                    }
                )
            logger.info(
                "EVALUATION_COMPLETED | e1 | M=%d p=%d rep=%d | %s",
                M,
                p,
                rep,
                {
                    r["method"]: round(r["rel_distance"], 12)
                    for r in records[-len(params["methods"]) - 1 :]
                },
            )
    summary = {}
    for (M, p, method), group in _group(records, ("M", "p", "method")).items():
        distances = np.array([r["rel_distance"] for r in group])
        summary[f"M={M},p={p},{method}"] = {
            "n": len(group),
            "rel_distance_median": float(np.median(distances)),
            "rel_distance_max": float(np.max(distances)),
            "row_space_fraction_min": float(
                min(r["row_space_fraction"] for r in group)
            ),
            "train_mse_max": float(max(r["train_mse"] for r in group)),
            "all_converged": bool(all(r["converged"] for r in group)),
        }
    return {
        "groups": summary,
        "paper_value": "rel_distance -> 0 for gd, momentum, krr (Thm. 7); adam not covered",
    }, records


# ---------------------------------------------------------------------------
# E2 (Thm. 1, Eqs. 13-14, 16): RF regression approximates f_MNLS
# ---------------------------------------------------------------------------


def run_e2(params: dict, seed: int, device: str):
    records = []
    p = params["p"]
    for M in params["M_list"]:
        for data_seed in range(params["n_data_seeds"]):
            data_cfg = {
                "d": 1,
                "p": p,
                "M": M,
                "n_test": params["n_test_mc"],
                "target": params["target"],
                "sparsity": params.get("sparsity"),
                "include_constant": False,
            }
            dataset = data.generate_fourier_dataset(
                data_cfg, seed, ("e2", M, data_seed)
            )
            Phi, y = dataset["Phi_train"], dataset["y_train"]
            beta_mnls = linear_models.mnls_weights(Phi, y)
            lambda_min = float(np.linalg.eigvalsh(Phi @ Phi.T)[0])
            for mode in params["q_modes"]:
                q = linear_models.rf_sampling_distribution(p, mode, beta_mnls, False)
                for D in params["D_list"]:
                    for draw in range(params["n_rf_draws"]):
                        rng = stream(seed, "model", "e2", M, data_seed, mode, D, draw)
                        weights = linear_models.rf_feature_weights(rng, q, D)
                        beta_rf = linear_models.rf_regression_weights(
                            Phi, y, weights, False
                        )
                        delta = beta_rf - beta_mnls
                        error_mc = float(
                            np.sqrt(np.mean((dataset["Phi_test"] @ delta) ** 2))
                        )
                        records.append(
                            {
                                "M": M,
                                "p": p,
                                "data_seed": data_seed,
                                "q_mode": mode,
                                "D": D,
                                "draw": draw,
                                "lambda_min_K": lambda_min,
                                "error_l2mu_exact": _l2_mu_distance(delta, p, False),
                                "error_l2mu_mc": error_mc,
                                "train_mse_rf": float(
                                    np.mean((Phi @ beta_rf - y) ** 2)
                                ),
                                "thm1_bound_shape": M / (math.sqrt(D) * lambda_min),
                                "mnls_norm": float(np.linalg.norm(beta_mnls)),
                                "rf_norm": float(np.linalg.norm(beta_rf)),
                            }
                        )
            logger.info(
                "EVALUATION_COMPLETED | e2 | M=%d data_seed=%d | lambda_min=%.4f",
                M,
                data_seed,
                lambda_min,
            )
    summary = {}
    for (M, mode), group in _group(records, ("M", "q_mode")).items():
        by_D = _group(group, ("D",))
        Ds = sorted(key[0] for key in by_D)
        means = [
            float(np.mean([r["error_l2mu_exact"] for r in by_D[(D,)]])) for D in Ds
        ]
        summary[f"M={M},q={mode}"] = {
            "D": Ds,
            "mean_error": means,
            "mean_error_over_bound_shape": [
                float(
                    np.mean(
                        [
                            r["error_l2mu_exact"] / r["thm1_bound_shape"]
                            for r in by_D[(D,)]
                        ]
                    )
                )
                for D in Ds
            ],
            "loglog_slope_vs_D": analysis.loglog_slope(Ds, means)
            if len(Ds) > 2
            else None,
        }
    return {
        "groups": summary,
        "paper_value": "error O(M / (sqrt(D) lambda_min)): slope -1/2 in D",
    }, records


# ---------------------------------------------------------------------------
# E3 (Thms. 3, 9, Lemma 8): kernel eigenvalue concentration and MNLS norm
# ---------------------------------------------------------------------------


def run_e3(params: dict, seed: int, device: str):
    records = []
    for M in params["M_list"]:
        for p in params["p_list"]:
            for draw in range(params["n_draws"]):
                data_cfg = {
                    "d": 1,
                    "p": p,
                    "M": M,
                    "n_test": 0,
                    "target": params["target"],
                    "sparsity": params.get("sparsity"),
                    "include_constant": False,
                }
                dataset = data.generate_fourier_dataset(
                    data_cfg, seed, ("e3", M, p, draw)
                )
                Phi, y = dataset["Phi_train"], dataset["y_train"]
                K = Phi @ Phi.T
                eig = np.linalg.eigvalsh(K)
                off_diagonal = K - np.diag(np.diag(K))
                # s^2 = (1/M) sum_i sum_{j != i} k(x_i, x_j)^2 (proof of Thm. 9 / Lemma 7)
                s_sq = float(np.sum(off_diagonal**2) / M)
                beta_mnls = linear_models.mnls_weights(Phi, y)
                # Worst case allowed by ||y||_inf <= 1 (Thm. 3): Rademacher labels on the same inputs.
                # The S1 target is rescaled to sup |f*| <= 1, so its labels are only O(p^-1/2) and
                # would not probe the O(M) bound (amendment 2026-12-07, LOG.md).
                y_pm = stream(seed, "data", "e3", M, p, draw, "rademacher").choice(
                    [-1.0, 1.0], size=M
                )
                norm_pm = float(np.linalg.norm(linear_models.mnls_weights(Phi, y_pm)))
                records.append(
                    {
                        "M": M,
                        "p": p,
                        "draw": draw,
                        "mnls_norm_rademacher": norm_pm,
                        "rademacher_bound_sqrt_M_over_lambda_min": float(
                            math.sqrt(M / eig[0])
                        )
                        if eig[0] > 0
                        else float("inf"),
                        "lambda_min_K": float(eig[0]),
                        "lambda_max_K": float(eig[-1]),
                        "s_sq": s_sq,
                        "max_diag_error": float(np.max(np.abs(np.diag(K) - 1.0))),
                        "mnls_norm": float(np.linalg.norm(beta_mnls)),
                        "y_Kinv_y": float(y @ np.linalg.lstsq(K, y, rcond=None)[0]),
                        "max_abs_y": float(np.max(np.abs(y))),
                    }
                )
            logger.info("EVALUATION_COMPLETED | e3 | M=%d p=%d", M, p)
    summary = {}
    for (M, p), group in _group(records, ("M", "p")).items():
        above = sum(r["lambda_min_K"] > 0.5 for r in group)
        low, high = _wilson(above, len(group))
        summary[f"M={M},p={p}"] = {
            "M": M,
            "p": p,
            "p_over_M_sq": p / M**2,
            "prob_lambda_min_above_half": above / len(group),
            "prob_ci": [low, high],
            "s_sq": analysis.mean_ci([r["s_sq"] for r in group]),
            "s_sq_lemma8": (M - 1) / (2 * p),
            "mnls_norm_over_M": analysis.mean_ci([r["mnls_norm"] / M for r in group]),
            "mnls_norm_over_sqrtM": analysis.mean_ci(
                [r["mnls_norm"] / math.sqrt(M) for r in group]
            ),
            "lambda_min": analysis.mean_ci([r["lambda_min_K"] for r in group]),
            "s_sq_median": float(np.median([r["s_sq"] for r in group])),
            "rademacher_norm_over_M": analysis.mean_ci(
                [r["mnls_norm_rademacher"] / M for r in group]
            ),
            "rademacher_norm_over_sqrtM": analysis.mean_ci(
                [r["mnls_norm_rademacher"] / math.sqrt(M) for r in group]
            ),
            "rademacher_fraction_le_sqrt_2M": float(
                np.mean([r["mnls_norm_rademacher"] <= math.sqrt(2 * M) for r in group])
            ),
            "rademacher_fraction_le_sqrt_2M_given_lambda_min_above_half": float(
                np.mean(
                    [
                        r["mnls_norm_rademacher"] <= math.sqrt(2 * M)
                        for r in group
                        if r["lambda_min_K"] > 0.5
                    ]
                )
            )
            if above
            else None,
        }
    return {
        "groups": summary,
        "paper_value": "E[s^2] = (M-1)/(2p); P(lambda_min > 1/2) -> 1 for p >> M^2; ||beta_MNLS|| = O(M)",
    }, records


# ---------------------------------------------------------------------------
# E4 / E7 (Thms. 4, 10, 11; Sec. V A): random simple quantum Fourier models
# ---------------------------------------------------------------------------


def _simple_model_draw(encoding, n, observable_name, rng):
    N = 2**n
    eigenvalues = quantum.encoding_eigenvalues(encoding, n)
    frequencies, multiplicity = quantum.spectrum_multiplicity(eigenvalues)
    V = quantum.haar_unitary(rng, N)
    freqs, coefficients = quantum.simple_model_coefficients(
        V, quantum.observable(n, observable_name), eigenvalues
    )
    if not np.array_equal(freqs, frequencies):
        raise RuntimeError("Coefficient and multiplicity frequency grids differ")
    return eigenvalues, frequencies, coefficients, multiplicity, V


def _paper_norm_predictions(summary_row: dict, N: int) -> dict:
    """p/(N+1) for each candidate p counting (LOG.md, Paper Analysis)."""
    return {
        "p_full_over_N_plus_1": summary_row["spectrum_size_full"] / (N + 1),
        "p_pos_over_N_plus_1": summary_row["spectrum_size_positive"] / (N + 1),
        "p_feat_over_N_plus_1": 2 * summary_row["spectrum_size_positive"] / (N + 1),
        "sum_sq_all_expected": 1.0 / (N + 1),
    }


def run_e4(params: dict, seed: int, device: str):
    records = []
    for case in params["cases"]:
        encoding = case["encoding"]
        for n in case["n_list"]:
            for observable_name in case["observables"]:
                for sample in range(case["n_samples"]):
                    rng = stream(
                        seed, "model", "e4", encoding, n, observable_name, sample
                    )
                    _, frequencies, coefficients, multiplicity, _ = _simple_model_draw(
                        encoding, n, observable_name, rng
                    )
                    row = quantum.norm_summary(frequencies, coefficients, multiplicity)
                    records.append(
                        {
                            "encoding": encoding,
                            "n": n,
                            "N": 2**n,
                            "observable": observable_name,
                            "sample": sample,
                            **row,
                        }
                    )
                logger.info(
                    "EVALUATION_COMPLETED | e4 | encoding=%s n=%d observable=%s | samples=%d",
                    encoding,
                    n,
                    observable_name,
                    case["n_samples"],
                )
    summary = {}
    norm_keys = (
        "norm_sq_complex",
        "norm_sq_real_p_pos",
        "norm_sq_real_p_feat",
        "sum_sq_all",
        "var_x",
    )
    for (encoding, observable_name), group in _group(
        records, ("encoding", "observable")
    ).items():
        per_n = {}
        for (n,), rows in sorted(_group(group, ("n",)).items()):
            entry = {key: analysis.mean_ci([r[key] for r in rows]) for key in norm_keys}
            entry["variance_over_V"] = {
                key: float(np.var([r[key] for r in rows], ddof=1)) for key in norm_keys
            }
            entry["spectrum_size_full"] = rows[0]["spectrum_size_full"]
            entry["spectrum_size_positive"] = rows[0]["spectrum_size_positive"]
            entry["paper_predictions"] = _paper_norm_predictions(rows[0], 2**n)
            per_n[n] = entry
        ns = sorted(per_n)
        scaling = {}
        if len(ns) > 2:
            for key in ("norm_sq_complex", "norm_sq_real_p_pos"):
                fit = analysis.linear_slope(
                    ns, [math.log(per_n[n][key]["mean"]) for n in ns]
                )
                scaling[key] = {
                    **fit,
                    "base": math.exp(fit["slope"]),
                    "base_ci": [math.exp(fit["ci_low"]), math.exp(fit["ci_high"])],
                }
        summary[f"{encoding},{observable_name}"] = {
            "per_n": per_n,
            "scaling_in_n": scaling,
        }
    return {
        "groups": summary,
        "paper_value": "E||beta_Q||^2 = p/(N+1); Golomb ~ N (base 2), ternary ~ (3/2)^n",
    }, records


def run_e7(params: dict, seed: int, device: str):
    records = []
    for case in params["cases"]:
        encoding = case["encoding"]
        for n in case["n_list"]:
            for sample in range(case["n_samples"]):
                rng = stream(seed, "model", "e7", encoding, n, sample)
                eigenvalues, frequencies, coefficients, multiplicity, V = (
                    _simple_model_draw(encoding, n, params["observable"], rng)
                )
                row = quantum.norm_summary(frequencies, coefficients, multiplicity)
                x = data.sample_inputs(
                    stream(seed, "data", "e7", encoding, n, sample), params["n_mc"], 1
                )[:, 0]
                N = 2**n
                values = quantum.evaluate_circuit(
                    x,
                    np.full(N, 1 / math.sqrt(N), dtype=np.complex128),
                    eigenvalues,
                    V,
                    quantum.observable(n, params["observable"]),
                )
                records.append(
                    {
                        "encoding": encoding,
                        "n": n,
                        "sample": sample,
                        "var_x_exact": row["var_x"],
                        "var_x_mc": float(np.var(values, ddof=1)),
                        "norm_sq_real_p_pos": row["norm_sq_real_p_pos"],
                        "spectrum_size_positive": row["spectrum_size_positive"],
                        "norm_over_p_feat": row["norm_sq_real_p_pos"]
                        / (2 * row["spectrum_size_positive"]),
                    }
                )
            logger.info("EVALUATION_COMPLETED | e7 | encoding=%s n=%d", encoding, n)
    summary = {}
    for (encoding,), group in _group(records, ("encoding",)).items():
        per_n = {
            n: {
                "var_x_exact": analysis.mean_ci([r["var_x_exact"] for r in rows]),
                "var_x_mc": analysis.mean_ci([r["var_x_mc"] for r in rows]),
                "max_abs_var_minus_norm_over_p_feat": float(
                    max(abs(r["var_x_exact"] - r["norm_over_p_feat"]) for r in rows)
                ),
            }
            for (n,), rows in sorted(_group(group, ("n",)).items())
        }
        ns = sorted(per_n)
        fit = (
            analysis.linear_slope(
                ns, [math.log(per_n[n]["var_x_exact"]["mean"]) for n in ns]
            )
            if len(ns) > 2
            else None
        )
        summary[encoding] = {
            "per_n": per_n,
            "log_var_vs_n": fit,
            "base": math.exp(fit["slope"]) if fit else None,
        }
    return {
        "groups": summary,
        "paper_value": "Var_x f = ||beta||^2 / p; exponentially small in n for random V",
    }, records


# ---------------------------------------------------------------------------
# E5 (Thms. 5, 14, 15 / H5): re-uploading model norms
# ---------------------------------------------------------------------------


def h5_prediction(N: int, p: int, trace_O: float, trace_O_sq: float) -> float:
    """Eq. H5 with ||O||^2 read as the Frobenius norm Tr(O^2)."""
    return (N * trace_O_sq - trace_O**2) / (N * (N**2 - 1)) * N**2 * p / (
        N * (N + 1)
    ) + trace_O**2 / N**2


def run_e5(params: dict, seed: int, device: str):
    records = []
    for encoding in params["encodings"]:
        for n in params["n_list"][encoding]:
            N = 2**n
            eigenvalues = quantum.encoding_eigenvalues(encoding, n)
            frequencies, multiplicity = quantum.spectrum_multiplicity(eigenvalues)
            O = quantum.observable(n, params["observable"])  # noqa: E741
            for sample in range(params["n_samples"]):
                rng = stream(seed, "model", "e5", encoding, n, sample)
                V1, V2 = quantum.haar_unitary(rng, N), quantum.haar_unitary(rng, N)
                freqs, coefficients = quantum.reuploading_coefficients(
                    V1, V2, O, eigenvalues
                )
                row = quantum.norm_summary(freqs, coefficients, multiplicity)
                records.append(
                    {
                        "encoding": encoding,
                        "n": n,
                        "N": N,
                        "sample": sample,
                        **row,
                        "sum_multiplicity_sq": int(
                            np.sum(multiplicity.astype(np.int64) ** 2)
                        ),
                    }
                )
            logger.info("EVALUATION_COMPLETED | e5 | encoding=%s n=%d", encoding, n)
    summary = {}
    for (encoding, n), rows in _group(records, ("encoding", "n")).items():
        N = 2**n
        p_full = rows[0]["spectrum_size_full"]
        summary[f"{encoding},n={n}"] = {
            "norm_sq_complex": analysis.mean_ci([r["norm_sq_complex"] for r in rows]),
            "norm_sq_real_p_pos": analysis.mean_ci(
                [r["norm_sq_real_p_pos"] for r in rows]
            ),
            "sum_sq_all": analysis.mean_ci([r["sum_sq_all"] for r in rows]),
            "spectrum_size_full": p_full,
            "h5_prediction_p_full": h5_prediction(N, p_full, 0.0, float(N)),
            "p_full_over_N": p_full / N,
        }
    return {"groups": summary, "paper_value": "E||beta_Q||^2 = Eq. H5 ~ p/N"}, records


# ---------------------------------------------------------------------------
# E6 (Prop. 1): norm estimator from samples of f
# ---------------------------------------------------------------------------


def run_e6(params: dict, seed: int, device: str):
    records = []
    for n in params["n_list"]:
        N = 2**n
        for model_index in range(params["n_models"]):
            rng = stream(seed, "model", "e6", n, model_index)
            eigenvalues, frequencies, coefficients, multiplicity, V = (
                _simple_model_draw(params["encoding"], n, params["observable"], rng)
            )
            row = quantum.norm_summary(frequencies, coefficients, multiplicity)
            p = row["spectrum_size_positive"]
            exact_norm = math.sqrt(row["norm_sq_real_p_pos"])
            for K in params["K_list"]:
                for shots in params["shots_list"]:
                    for estimate in range(params["n_estimates"]):
                        sample_rng = stream(
                            seed, "data", "e6", n, model_index, K, shots, estimate
                        )
                        x = data.sample_inputs(sample_rng, K, 1)[:, 0]
                        values = quantum.evaluate_circuit(
                            x,
                            np.full(N, 1 / math.sqrt(N), dtype=np.complex128),
                            eigenvalues,
                            V,
                            quantum.observable(n, params["observable"]),
                        )
                        if shots > 0:
                            plus = sample_rng.binomial(
                                shots, np.clip((1 + values) / 2, 0.0, 1.0)
                            )
                            values = (2 * plus - shots) / shots
                        m1, m2 = float(np.mean(values)), float(np.mean(values**2))
                        radicand = p * (2 * m2 - m1**2)
                        estimate_norm = (
                            math.sqrt(radicand) if radicand > 0 else float("nan")
                        )
                        records.append(
                            {
                                "n": n,
                                "model": model_index,
                                "K": K,
                                "shots": shots,
                                "estimate": estimate,
                                "exact_norm": exact_norm,
                                "estimated_norm": estimate_norm,
                                "rel_error": abs(estimate_norm - exact_norm)
                                / exact_norm,
                            }
                        )
            logger.info(
                "EVALUATION_COMPLETED | e6 | n=%d model=%d | exact_norm=%.6f",
                n,
                model_index,
                exact_norm,
            )
    summary = {
        f"n={n},K={K},shots={shots}": {
            "rel_error": analysis.mean_ci([r["rel_error"] for r in rows]),
            "bias": analysis.mean_ci(
                [r["estimated_norm"] - r["exact_norm"] for r in rows]
            ),
        }
        for (n, K, shots), rows in _group(records, ("n", "K", "shots")).items()
    }
    return {
        "groups": summary,
        "paper_value": "||beta||_2 = sqrt(p (2 E[f^2] - E[f]^2)) (exact identity)",
    }, records


# ---------------------------------------------------------------------------
# E8 (Sec. IV E, App. I): discrete logarithm model
# ---------------------------------------------------------------------------


def run_e8(params: dict, seed: int, device: str):
    records = []
    for n in params["n_list"]:
        info = quantum.dlp_permutation(n)
        perm = info["perm"]
        signs = quantum.dlp_signs(perm)
        corners = (
            np.array(
                [[(k >> i) & 1 for i in range(n)] for k in range(2**n)],
                dtype=np.float64,
            )
            * np.pi
        )
        uniform = data.sample_inputs(
            stream(seed, "data", "e8", n), params["n_uniform"], n
        )
        expansion_error = 0.0
        for points in (corners, uniform):
            direct = quantum.dlp_direct(points, perm, n)
            expanded = quantum.dlp_basis_functions(points, n) @ signs
            expansion_error = max(
                expansion_error, float(np.max(np.abs(direct - expanded)))
            )
        phi_corners = quantum.dlp_basis_functions(corners, n)
        f_corners = phi_corners @ signs
        f_uniform = quantum.dlp_basis_functions(uniform, n) @ signs
        cosine = quantum.dlp_cosine_coefficients(signs, n)
        orders = np.array([bin(t).count("1") for t in range(2**n)])
        var_uniform_exact = float(np.sum(cosine[1:] ** 2 * 2.0 ** (-orders[1:])))
        phi_norm_mu = np.sqrt(np.mean(phi_corners**2, axis=0))
        records.append(
            {
                "n": n,
                "N": 2**n,
                "q": info["q"],
                "g": info["g"],
                "is_permutation": bool(np.array_equal(np.sort(perm), np.arange(2**n))),
                "g_is_primitive_root": quantum.is_primitive_root(info["g"], info["q"]),
                "max_expansion_error": expansion_error,
                "mean_phi_sq_corners": float(np.mean(phi_corners**2)),
                "mean_phi_sq_expected": 2.0**-n,
                "rf_factor_max": float(np.max(np.abs(signs) * 2**n * phi_norm_mu)),
                "rf_factor_expected": math.sqrt(2) ** n,
                "var_corners": float(np.var(f_corners)),
                "mean_corners": float(np.mean(f_corners)),
                "var_uniform_exact": var_uniform_exact,
                "var_uniform_mc": float(np.var(f_uniform, ddof=1)),
                "fraction_plus_one": float(np.mean(signs == 1)),
            }
        )
        logger.info(
            "EVALUATION_COMPLETED | e8 | n=%d | q=%d g=%d | expansion_error=%.2e",
            n,
            info["q"],
            info["g"],
            expansion_error,
        )
    return {
        "per_n": {r["n"]: r for r in records},
        "paper_value": "f = sum_y b_y phi_y; E[phi_y^2] = 2^-n on {0, pi}^n; RF factor sqrt(2)^n; Var = 1/4 (paper)",
    }, records


# ---------------------------------------------------------------------------
# E9 (Thm. 6, App. J): bounded, non-concentrated, large-norm functions
# ---------------------------------------------------------------------------


def run_e9(params: dict, seed: int, device: str):
    records = []
    delta = params["delta"]
    for point in params["grid"]:
        d, L = point["d"], point["L"]
        omegas = (
            data.integer_spectrum(d, L=L) if d > 1 else data.integer_spectrum(1, p=L)
        )
        p = omegas.shape[0]
        grid_size = params["grid_size_by_d"][str(d)]
        for c in params["c_list"]:
            sigma = data.thm6_sigma(d, L, c)
            for draw in range(params["n_draws"]):
                beta = data.thm6_coefficients(
                    stream(seed, "model", "e9", d, L, c, draw), p, sigma
                )
                norm_sq = float(beta @ beta)
                x = data.sample_inputs(
                    stream(seed, "data", "e9", d, L, c, draw), params["n_mc"], d
                )
                values = analysis.fourier_values(x, omegas, beta, False)
                sup = analysis.estimate_sup_abs(
                    omegas, beta, False, grid_size, params["n_refine"]
                )
                records.append(
                    {
                        "d": d,
                        "L": L,
                        "p": p,
                        "c": c,
                        "sigma": sigma,
                        "draw": draw,
                        "norm_sq": norm_sq,
                        "norm_sq_expected": 2 / 3 * p * sigma**2,
                        "item1_deviation": abs(norm_sq - 2 / 3 * p * sigma**2),
                        "item1_bound": sigma**2 * math.sqrt(p * math.log(2 / delta)),
                        "var_exact": norm_sq / p,
                        "var_mc": float(np.var(values, ddof=1)),
                        "item2_lower_bound": 2 / 3 * sigma**2
                        - sigma**2 / math.sqrt(p) * math.sqrt(math.log(2 / delta)),
                        "sup_abs_lower_bound": sup["refined_max"],
                        "sup_grid_max": sup["grid_max"],
                    }
                )
            logger.info(
                "EVALUATION_COMPLETED | e9 | d=%d L=%d c=%g | sigma=%.4g",
                d,
                L,
                c,
                sigma,
            )
    summary = {}
    for (d, L, c), rows in _group(records, ("d", "L", "c")).items():
        summary[f"d={d},L={L},c={c}"] = {
            "p": rows[0]["p"],
            "sigma": rows[0]["sigma"],
            "norm_sq": analysis.mean_ci([r["norm_sq"] for r in rows]),
            "norm_sq_expected": rows[0]["norm_sq_expected"],
            "item1_fraction_holds": float(
                np.mean([r["item1_deviation"] <= r["item1_bound"] for r in rows])
            ),
            "item2_fraction_holds": float(
                np.mean([r["var_exact"] >= r["item2_lower_bound"] for r in rows])
            ),
            "item3_fraction_sup_le_1": float(
                np.mean([r["sup_abs_lower_bound"] <= 1.0 for r in rows])
            ),
            "sup_abs_max": float(max(r["sup_abs_lower_bound"] for r in rows)),
            "sup_is_lower_bound": True,
        }
    return {
        "groups": summary,
        "paper_value": "||beta||^2 ~ (2/3) p sigma^2; Var >= (2/3) sigma^2 - ...; |f| <= 1 w.h.p.",
    }, records


# ---------------------------------------------------------------------------
# E10 (Thm. 8, Cor. 1): sup-distance vs norm gap for interpolating models
# ---------------------------------------------------------------------------


def _thm8_c_for_points(X, omegas, include_constant):
    P = data.feature_dimension(omegas.shape[0], include_constant)
    Phi = data.fourier_features(X, omegas, include_constant)
    lam = float(np.linalg.eigvalsh(Phi @ Phi.T)[0])
    # lambda_min <= 0 (to rounding) means the point set does not span the features: no valid c.
    return math.sqrt(P) / math.sqrt(lam) if lam > 1e-12 else float("nan")


def thm8_constant(rng, omegas, include_constant, n_point_sets):
    """Thm. 8 constant c = sqrt(P) lambda_min(K_P)^-1/2 (P = feature dimension).

    The inequality holds for any P-point set with independent features, so the
    smallest c found is used. Candidates: ``n_point_sets`` random sets and, for
    d = 1, the equispaced design x_k = 2 pi k / (P + 1), k = 1..P, on which
    Fourier features are well conditioned (random sets of exactly P points are
    nearly singular; amendment 2026-12-07, LOG.md).

    Returns
    -------
    dict
        ``c`` (the minimum over valid sets), ``c_random_min`` and ``c_equispaced``
        (NaN when not valid).
    """
    P = data.feature_dimension(omegas.shape[0], include_constant)
    random_values = [
        _thm8_c_for_points(
            data.sample_inputs(rng, P, omegas.shape[1]), omegas, include_constant
        )
        for _ in range(n_point_sets)
    ]
    c_random = (
        float(np.nanmin(random_values))
        if not np.all(np.isnan(random_values))
        else float("nan")
    )
    c_equispaced = float("nan")
    if omegas.shape[1] == 1:
        X = (2 * np.pi * np.arange(1, P + 1) / (P + 1))[:, None]
        c_equispaced = _thm8_c_for_points(X, omegas, include_constant)
    valid = [c for c in (c_random, c_equispaced) if not math.isnan(c)]
    c_pivoted = float("nan")
    if not valid and omegas.shape[1] == 1:
        # Fallback (Phase 4 amendment 2026-12-08T14:15Z), used only when both designs above
        # fail, so E10/E11 are unchanged. For a non-contiguous spectrum with max frequency W
        # the (P + 1)-point grid aliases; on the (2W + 1)-point grid the features are
        # orthogonal, and pivoted QR picks P well-conditioned points from it.
        width = int(np.max(np.abs(omegas)))
        grid = (2 * np.pi * np.arange(2 * width + 1) / (2 * width + 1))[:, None]
        Phi_grid = data.fourier_features(grid, omegas, include_constant)
        _, _, pivots = scipy.linalg.qr(Phi_grid.T, pivoting=True, mode="economic")
        c_pivoted = _thm8_c_for_points(
            grid[np.sort(pivots[:P])], omegas, include_constant
        )
        if not math.isnan(c_pivoted):
            valid = [c_pivoted]
            logger.info(
                "Thm. 8 constant: random and equispaced designs singular; pivoted-grid design c=%.3f",
                c_pivoted,
            )
    if not valid:
        raise ValueError("No point set gave a valid Thm. 8 constant")
    return {
        "c": min(valid),
        "c_random_min": c_random,
        "c_equispaced": c_equispaced,
        "c_pivoted_grid": c_pivoted,
    }


def run_e10(params: dict, seed: int, device: str):
    records = []
    M, p = params["M"], params["p"]
    for rep in range(params["repetitions"]):
        data_cfg = {
            "d": 1,
            "p": p,
            "M": M,
            "n_test": 0,
            "target": params["target"],
            "sparsity": params.get("sparsity"),
            "include_constant": False,
        }
        dataset = data.generate_fourier_dataset(data_cfg, seed, ("e10", rep))
        Phi, y, omegas = dataset["Phi_train"], dataset["y_train"], dataset["omegas"]
        beta_mnls = linear_models.mnls_weights(Phi, y)
        rows = linear_models.row_space_basis(Phi)
        model_rng = stream(seed, "model", "e10", rep)
        c_info = thm8_constant(model_rng, omegas, False, params["n_point_sets"])
        c = c_info["c"]
        for scale in params["null_scales"]:
            u = model_rng.standard_normal(Phi.shape[1])
            u -= rows @ (rows.T @ u)
            u *= scale * np.linalg.norm(beta_mnls) / np.linalg.norm(u)
            beta_q = beta_mnls + u
            sup = analysis.estimate_sup_abs(
                omegas,
                beta_q - beta_mnls,
                False,
                params["grid_size"],
                params["n_refine"],
            )
            gap = float(np.linalg.norm(beta_q) - np.linalg.norm(beta_mnls))
            records.append(
                {
                    "repetition": rep,
                    "null_scale": scale,
                    "thm8_c": c,
                    "thm8_c_random_min": c_info["c_random_min"],
                    "thm8_c_equispaced": c_info["c_equispaced"],
                    "interpolation_mse": float(np.mean((Phi @ beta_q - y) ** 2)),
                    "sup_gap_lower_bound": sup["refined_max"],
                    "e34_rhs": float(
                        math.sqrt(
                            max(
                                np.dot(beta_q, beta_q) - np.dot(beta_mnls, beta_mnls),
                                0.0,
                            )
                        )
                    ),
                    "norm_gap": gap,
                    "e35_rhs_with_lower_bound_sup": c * sup["refined_max"],
                }
            )
            r = records[-1]
            r["e34_holds"] = bool(r["sup_gap_lower_bound"] <= r["e34_rhs"] * (1 + 1e-9))
            r["e35_holds"] = bool(
                r["norm_gap"] <= r["e35_rhs_with_lower_bound_sup"] * (1 + 1e-9)
            )
        logger.info("EVALUATION_COMPLETED | e10 | rep=%d | c=%.4g", rep, c)
    summary = {
        "n": len(records),
        "e34_fraction_holds": float(np.mean([r["e34_holds"] for r in records])),
        "e35_fraction_holds": float(np.mean([r["e35_holds"] for r in records])),
        "e35_tightness": analysis.mean_ci(
            [
                r["norm_gap"] / r["e35_rhs_with_lower_bound_sup"]
                for r in records
                if r["e35_rhs_with_lower_bound_sup"] > 0
            ]
        ),
        "e34_tightness": analysis.mean_ci(
            [
                r["sup_gap_lower_bound"] / r["e34_rhs"]
                for r in records
                if r["e34_rhs"] > 0
            ]
        ),
        "note": "sup is a lower bound: E35 holding with it is conclusive; E34 holding with it is necessary only",
    }
    return {
        "summary": summary,
        "paper_value": "E34 and E35 hold for every interpolating model",
    }, records


# ---------------------------------------------------------------------------
# E11 (extension): do trained VQCs leave the MNLS?
# ---------------------------------------------------------------------------


def _spectrum_for_encoding(encoding: str, n: int) -> tuple[np.ndarray, bool]:
    """Feature-map frequencies {1..W} of the encoding, and whether a constant feature is needed."""
    frequencies, multiplicity = quantum.spectrum_multiplicity(
        quantum.encoding_eigenvalues(encoding, n)
    )
    positive = frequencies[(frequencies > 0) & (multiplicity > 0)]
    if not np.array_equal(positive, np.arange(1, positive.max() + 1)):
        raise ValueError(
            f"{encoding} spectrum is not contiguous; E11 needs a contiguous spectrum"
        )
    # Ternary/Golomb eigenvalues are distinct, so c_0 = Tr(O)/N = 0 and no constant is needed.
    needs_constant = (
        len(set(np.round(quantum.encoding_eigenvalues(encoding, n), 9))) < 2**n
    )
    return positive[:, None], needs_constant


def _test_mse(Phi_test, beta, y_test):
    return float(np.mean((Phi_test @ beta - y_test) ** 2))


def overparameterised_dataset(
    params: dict,
    seed: int,
    omegas: np.ndarray,
    include_constant: bool,
    M: int,
    data_key: tuple,
) -> dict:
    """S1 dataset on the given spectrum plus its MNLS solution (E11 and its photonic analogue P11).

    Raises
    ------
    ValueError
        If ``M`` is not below the number of features (the regime of the paper).
    """
    p = omegas.shape[0]
    n_features = data.feature_dimension(p, include_constant)
    if M >= n_features:
        raise ValueError(
            f"Needs the overparameterised regime M < n_features ({M} >= {n_features})"
        )
    data_cfg = {
        "d": 1,
        "p": p,
        "omegas": omegas,
        "M": M,
        "n_test": params["n_test"],
        "target": params["target"],
        "sparsity": params.get("sparsity"),
        "include_constant": include_constant,
    }
    dataset = data.generate_fourier_dataset(data_cfg, seed, data_key)
    dataset["beta_mnls"] = linear_models.mnls_weights(
        dataset["Phi_train"], dataset["y_train"]
    )
    dataset["row_basis"] = linear_models.row_space_basis(dataset["Phi_train"])
    dataset["n_features"] = n_features
    return dataset


def classical_baselines(
    params: dict,
    seed: int,
    stream_key: tuple,
    dataset: dict,
    omegas: np.ndarray,
    include_constant: bool,
) -> tuple[dict, float]:
    """Baselines B1-B4 (LOG.md, Fair Baseline Plan) and the Thm. 8 constant on one dataset.

    ``stream_key`` identifies the case in the keyed seed streams; E11 passes
    ``(encoding, n, repetition)`` so its streams are unchanged by this refactor.

    Returns
    -------
    tuple
        ``(baseline metrics, thm8 c)``.
    """
    Phi, y = dataset["Phi_train"], dataset["y_train"]
    Phi_test, y_test = dataset["Phi_test"], dataset["y_test"]
    beta_mnls, beta_star = dataset["beta_mnls"], dataset["beta_star"]
    p, M = omegas.shape[0], Phi.shape[0]
    baseline = {
        "B1_mnls_test_mse": _test_mse(Phi_test, beta_mnls, y_test),
        "mnls_norm": float(np.linalg.norm(beta_mnls)),
        "mnls_rel_distance_to_target": float(
            np.linalg.norm(beta_mnls - beta_star) / np.linalg.norm(beta_star)
        ),
    }
    q = linear_models.rf_sampling_distribution(p, "uniform", None, include_constant)
    for factor in params["rf_D_factors"]:
        errors = []
        for draw in range(params["rf_draws"]):
            weights = linear_models.rf_feature_weights(
                stream(seed, "model", "e11_rf", *stream_key, factor, draw),
                q,
                factor * M,
            )
            errors.append(
                _test_mse(
                    Phi_test,
                    linear_models.rf_regression_weights(
                        Phi, y, weights, include_constant
                    ),
                    y_test,
                )
            )
        baseline[f"B2_rf_D{factor}M_test_mse"] = float(np.mean(errors))
    splits = linear_models.fold_indices(
        stream(seed, "model", "e11_cv", *stream_key), M, params["cv_folds"]
    )
    ridge = linear_models.kernel_ridge_cv(Phi @ Phi.T, y, params["ridge_grid"], splits)
    beta_ridge = (
        Phi.T
        @ np.linalg.lstsq(Phi @ Phi.T + ridge["ridge"] * np.eye(M), y, rcond=None)[0]
    )
    baseline["B3_ridge_cv_test_mse"] = _test_mse(Phi_test, beta_ridge, y_test)
    baseline["B3_ridge"] = ridge["ridge"]
    rbf = linear_models.rbf_krr_cv(
        dataset["X_train"], y, params["rbf_gamma_grid"], params["ridge_grid"], splits
    )
    rbf_prediction = (
        linear_models.rbf_kernel(dataset["X_test"], dataset["X_train"], rbf["gamma"])
        @ rbf["alpha"]
    )
    baseline["B4_rbf_cv_test_mse"] = float(np.mean((rbf_prediction - y_test) ** 2))
    baseline["B4_gamma"], baseline["B4_ridge"] = rbf["gamma"], rbf["ridge"]
    c_thm8 = thm8_constant(
        stream(seed, "model", "e11_c", *stream_key),
        omegas,
        include_constant,
        params["n_point_sets"],
    )["c"]
    return baseline, c_thm8


def trained_model_record(
    model,
    fit: dict,
    dataset: dict,
    omegas: np.ndarray,
    include_constant: bool,
    params: dict,
    c_thm8: float,
) -> dict:
    """Compare a trained Fourier model's weights with beta_MNLS (E11 and P11 metrics).

    ``model.fourier_coefficients()`` must return the exact ``(frequencies,
    coefficients)`` of f(x) = sum_omega c_omega e^{i omega x}.
    """
    Phi, y = dataset["Phi_train"], dataset["y_train"]
    beta_mnls, beta_star = dataset["beta_mnls"], dataset["beta_star"]
    frequencies, coefficients = model.fourier_coefficients()
    beta_q = quantum.real_feature_weights(
        frequencies, coefficients, omegas, include_constant
    )
    diagnostics = linear_models.weight_diagnostics(
        beta_q, beta_mnls, dataset["row_basis"]
    )
    sup = analysis.estimate_sup_abs(
        omegas,
        beta_q - beta_mnls,
        include_constant,
        params["grid_size"],
        params["n_refine"],
    )
    return {
        "n_parameters": model.n_parameters(),
        "steps": fit["steps"],
        "train_mse": fit["train_mse"],
        "interpolated": fit["interpolated"],
        "beta_feature_train_mse": float(np.mean((Phi @ beta_q - y) ** 2)),
        **diagnostics,
        "rel_distance_to_target": float(
            np.linalg.norm(beta_q - beta_star) / np.linalg.norm(beta_star)
        ),
        "test_mse": _test_mse(dataset["Phi_test"], beta_q, dataset["y_test"]),
        "sup_gap_lower_bound": sup["refined_max"],
        "thm8_c": c_thm8,
        "norm_gap": diagnostics["norm"] - diagnostics["mnls_norm"],
    }


def run_e11(params: dict, seed: int, device: str):
    records = []
    baselines = []
    torch_device = torch.device(device)
    logger.info("TRAINING_STARTED | experiment=e11 | device=%s", torch_device)
    for case in params["cases"]:
        encoding, n, M = case["encoding"], case["n"], case["M"]
        omegas, include_constant = _spectrum_for_encoding(encoding, n)
        p = omegas.shape[0]
        for rep in range(params["repetitions"]):
            dataset = overparameterised_dataset(
                params, seed, omegas, include_constant, M, ("e11", encoding, n, M, rep)
            )
            y = dataset["y_train"]
            base = {
                "encoding": encoding,
                "n": n,
                "M": M,
                "p": p,
                "n_features": dataset["n_features"],
                "repetition": rep,
            }
            baseline_metrics, c_thm8 = classical_baselines(
                params, seed, (encoding, n, rep), dataset, omegas, include_constant
            )
            baseline = {**base, **baseline_metrics}
            baselines.append(baseline)
            logger.info(
                "EVALUATION_COMPLETED | e11 baselines | %s n=%d rep=%d | mnls_test_mse=%.3e",
                encoding,
                n,
                rep,
                baseline["B1_mnls_test_mse"],
            )

            X_t = torch.as_tensor(dataset["X_train"][:, 0], device=torch_device)
            y_t = torch.as_tensor(y, device=torch_device)
            for depth in case["depths"]:
                for init in params["inits"]:
                    for optimizer_name in params["optimizers"]:
                        candidates = []
                        for lr in params["lr_grid"][optimizer_name]:
                            generator = torch.Generator().manual_seed(
                                int(
                                    stream(
                                        seed,
                                        "model",
                                        "e11",
                                        encoding,
                                        n,
                                        rep,
                                        depth,
                                        init,
                                        optimizer_name,
                                        lr,
                                    ).integers(2**62)
                                )
                            )
                            model = vqc.HardwareEfficientVQC(
                                n,
                                depth,
                                encoding,
                                params["observable"],
                                init,
                                params["init_scale"],
                                generator,
                                torch_device,
                            )
                            fit = vqc.train_vqc(
                                model,
                                X_t,
                                y_t,
                                optimizer_name,
                                lr,
                                params["max_steps"],
                                params["target_mse"],
                                params["checkpoint_every"],
                                f"{encoding} n={n} rep={rep} depth={depth} init={init} lr={lr}",
                            )
                            candidates.append((fit["train_mse"], lr, fit, model))
                        # lr chosen on the final training loss only (LOG.md, Fair Baseline Plan).
                        _, lr, fit, model = min(candidates, key=lambda item: item[0])
                        record = {
                            **base,
                            "depth": depth,
                            "init": init,
                            "optimizer": optimizer_name,
                            "lr_selected": lr,
                            "lr_candidates_train_mse": {
                                str(c[1]): c[0] for c in candidates
                            },
                            **trained_model_record(
                                model,
                                fit,
                                dataset,
                                omegas,
                                include_constant,
                                params,
                                c_thm8,
                            ),
                        }
                        records.append(record)
                        logger.info(
                            "EVALUATION_COMPLETED | e11 | %s n=%d rep=%d depth=%d init=%s opt=%s | interpolated=%s rel_distance=%.4f norm_ratio=%.4f",
                            encoding,
                            n,
                            rep,
                            depth,
                            init,
                            optimizer_name,
                            fit["interpolated"],
                            record["rel_distance"],
                            record["norm_ratio"],
                        )
    summary = {}
    for key, rows in _group(
        records, ("encoding", "n", "depth", "init", "optimizer")
    ).items():
        distances = np.array([r["rel_distance"] for r in rows])
        interpolated = [r for r in rows if r["interpolated"]]
        far = (
            bool(np.median(distances) > 0.1 and np.min(distances) > 0.05)
            if rows
            else False
        )
        summary[",".join(map(str, key))] = {
            "n_runs": len(rows),
            "n_interpolated": len(interpolated),
            "rel_distance_median": float(np.median(distances)),
            "rel_distance_range": [float(distances.min()), float(distances.max())],
            "norm_ratio_median": float(np.median([r["norm_ratio"] for r in rows])),
            "row_space_fraction_median": float(
                np.median([r["row_space_fraction"] for r in rows])
            ),
            "far_from_mnls_rule": far,
            "test_mse": analysis.mean_ci([r["test_mse"] for r in rows]),
        }
    baseline_summary = {}
    for key, rows in _group(baselines, ("encoding", "n")).items():
        metric_keys = [k for k in rows[0] if k.endswith("_test_mse")]
        baseline_summary[",".join(map(str, key))] = {
            k: analysis.mean_ci([r[k] for r in rows]) for k in metric_keys
        }
    return (
        {
            "groups": summary,
            "baselines": baseline_summary,
            "decision_rule": "far from MNLS if median rel_distance > 0.1 and all 5-seed values > 0.05 (range excludes 0.05)",
            "extension": True,
        },
        records + [{"baseline": True, **b} for b in baselines],
    )


EXPERIMENTS = {
    "e1_mnls_convergence": (run_e1, True),
    "e2_rf_dequantization": (run_e2, False),
    "e3_kernel_concentration": (run_e3, False),
    "e4_random_quantum_norms": (run_e4, False),
    "e5_reuploading_norms": (run_e5, False),
    "e6_norm_estimator": (run_e6, False),
    "e7_concentration": (run_e7, False),
    "e8_discrete_log": (run_e8, False),
    "e9_thm6_functions": (run_e9, False),
    "e10_lipschitz": (run_e10, False),
    "e11_vqc_vs_mnls": (run_e11, True),
}
"""Experiment name -> (function, has iterative training)."""
