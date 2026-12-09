"""Phase 4 photonic experiments P5 and P11 (MerLin adaptation; LOG.md, Phase 4 Adaptation Plan).

* P5 (analogue of E5/E7): random photonic Fourier models with Haar interferometers
  on U(m) (arm ``photonic``, simulated by MerLin), against Haar unitaries on U(N)
  on the same Fock space (arm ``unitary_2design``, NumPy, the paper's assumption).
* P11 (analogue of E11): trainable MZI meshes fitted to the same overparameterised
  Fourier data as E11, compared with beta_MNLS and the classical baselines B1-B4.

Both return ``(summary, records)`` like ``lib/experiments.py``.
"""

from __future__ import annotations

import logging
import math
import time

import numpy as np
import torch

from . import analysis, photonic_merlin, quantum, vqc
from .experiments import (
    _group,
    classical_baselines,
    overparameterised_dataset,
    trained_model_record,
)
from .seeding import stream

logger = logging.getLogger(__name__)

INTERPOLATION_MSE = 1e-8


def two_design_sum_sq(observable_diag: np.ndarray) -> float:
    """E_V <phi| V^dag O V |phi>^2 for Haar V on U(N): (Tr O^2 + (Tr O)^2) / (N (N + 1)).

    By Parseval this is E Sum_omega |c_omega|^2 = E E_x f^2 for any fixed state
    before V and any encoding.
    """
    N = observable_diag.size
    return float(
        (np.sum(observable_diag**2) + np.sum(observable_diag) ** 2) / (N * (N + 1))
    )


def photonic_spectrum(encoding: str, n_photons: int, n_modes: int):
    """Frequencies -W..W with multiplicities, and the positive frequencies actually present.

    The exponential encoding's spectrum has gaps for m >= 4 (occupations must sum to
    n), so the P11 feature map uses the model's own positive spectrum, which the
    paper's Eq. 15 allows for any frequency set (Amendment 2026-12-08T12:55Z, LOG.md).
    """
    eigenvalues = photonic_merlin.encoding_eigenvalues(encoding, n_photons, n_modes)
    frequencies, multiplicity = quantum.spectrum_multiplicity(eigenvalues.astype(float))
    positive = frequencies[(frequencies > 0) & (multiplicity > 0)]
    return frequencies, multiplicity, positive[:, None]


def _draw_record(frequencies, coefficients, multiplicity) -> dict:
    row = quantum.norm_summary(frequencies, coefficients, multiplicity)
    c0_sq = row["c0_real"] ** 2 + row["c0_imag"] ** 2
    p_pos = row["spectrum_size_positive"]
    # Var_x f = ||beta_nonconstant||^2 / p_feat with p_feat = 2 p_pos (the E7 identity;
    # the photonic models have c_0 != 0, so the constant feature is removed first).
    row["norm_over_p_feat_nonconstant"] = (
        row["norm_sq_real_p_pos"] - p_pos * c0_sq
    ) / (2 * p_pos)
    row["out_of_spectrum_max_abs"] = float(
        np.max(np.abs(coefficients[multiplicity == 0]), initial=0.0)
    )
    return row


def run_p5(params: dict, seed: int, device: str):
    """P5: norms and concentration of random photonic vs 2-design Fourier models."""
    readout = params["readout"]
    records = []
    for encoding in params["encodings"]:
        for n_photons, n_modes in params["configs"]:
            basis = photonic_merlin.fock_basis(n_photons, n_modes)
            N = len(basis)
            frequencies, multiplicity, _ = photonic_spectrum(
                encoding, n_photons, n_modes
            )
            in_index = basis.index(
                tuple(photonic_merlin.input_state(n_photons, n_modes))
            )
            started = time.perf_counter()
            for arm in params["arms"]:
                for sample in range(params["n_samples"]):
                    rng = stream(
                        seed, "model", "p5", arm, encoding, n_photons, n_modes, sample
                    )
                    extra = {}
                    if arm == "photonic":
                        U1 = quantum.haar_unitary(rng, n_modes)
                        U2 = quantum.haar_unitary(rng, n_modes)
                        model = photonic_merlin.PhotonicFourierModel(
                            encoding, n_photons, n_modes, readout, U1=U1, U2=U2
                        )
                        freqs, coefficients = model.fourier_coefficients()
                        if sample == 0:
                            # Independent permanent-based simulation of the same draw.
                            psi0 = photonic_merlin.fock_unitary(U1, n_photons)[
                                :, in_index
                            ]
                            _, reference = photonic_merlin.reference_coefficients(
                                psi0,
                                photonic_merlin.fock_unitary(U2, n_photons),
                                encoding,
                                n_photons,
                                n_modes,
                                readout,
                            )
                            extra["max_abs_diff_vs_permanent_reference"] = float(
                                np.max(np.abs(coefficients - reference))
                            )
                    elif arm == "unitary_2design":
                        V1 = quantum.haar_unitary(rng, N)
                        V2 = quantum.haar_unitary(rng, N)
                        freqs, coefficients = photonic_merlin.reference_coefficients(
                            V1[:, in_index], V2, encoding, n_photons, n_modes, readout
                        )
                    else:
                        raise ValueError(f"Unknown P5 arm {arm!r}")
                    if not np.array_equal(freqs, frequencies):
                        raise RuntimeError(
                            "Coefficient grid does not match the spectrum"
                        )
                    records.append(
                        {
                            "arm": arm,
                            "readout": readout,
                            "encoding": encoding,
                            "n_photons": n_photons,
                            "n_modes": n_modes,
                            "N": N,
                            "sample": sample,
                            **_draw_record(freqs, coefficients, multiplicity),
                            **extra,
                        }
                    )
            logger.info(
                "EVALUATION_COMPLETED | p5 | encoding=%s n=%d m=%d N=%d | %.1f s",
                encoding,
                n_photons,
                n_modes,
                N,
                time.perf_counter() - started,
            )
    summary = {}
    for (arm, encoding, n_photons, n_modes), rows in _group(
        records, ("arm", "encoding", "n_photons", "n_modes")
    ).items():
        N = rows[0]["N"]
        predicted = two_design_sum_sq(
            photonic_merlin.observable_diagonal(n_photons, n_modes, readout)
        )
        p_full = rows[0]["spectrum_size_full"]
        sum_sq = analysis.mean_ci([r["sum_sq_all"] for r in rows])
        group = {
            "N": N,
            "spectrum_size_full": p_full,
            "spectrum_size_positive": rows[0]["spectrum_size_positive"],
            "sum_sq_all": sum_sq,
            "two_design_sum_sq": predicted,
            "two_design_inside_ci": bool(
                sum_sq["ci_low"] <= predicted <= sum_sq["ci_high"]
            ),
            "ratio_to_two_design": sum_sq["mean"] / predicted,
            "norm_sq_complex": analysis.mean_ci([r["norm_sq_complex"] for r in rows]),
            "two_design_norm_sq_complex": p_full * predicted,
            "var_x": analysis.mean_ci([r["var_x"] for r in rows]),
            "max_abs_var_identity_error": float(
                max(abs(r["var_x"] - r["norm_over_p_feat_nonconstant"]) for r in rows)
            ),
            "max_out_of_spectrum": float(
                max(r["out_of_spectrum_max_abs"] for r in rows)
            ),
        }
        checks = [
            r["max_abs_diff_vs_permanent_reference"]
            for r in rows
            if "max_abs_diff_vs_permanent_reference" in r
        ]
        if checks:
            group["max_abs_diff_vs_permanent_reference"] = float(max(checks))
        summary[f"{arm},{encoding},n={n_photons},m={n_modes}"] = group
    concentration = {}
    for (arm, encoding), rows in _group(records, ("arm", "encoding")).items():
        per_config = _group(rows, ("N",))
        Ns = sorted(N for (N,) in per_config)
        if len(Ns) > 2:
            fit = analysis.loglog_slope(
                Ns,
                [float(np.mean([r["var_x"] for r in per_config[(N,)]])) for N in Ns],
            )
            concentration[f"{arm},{encoding}"] = {
                "loglog_slope_var_x_vs_N": fit,
                "two_design_reference_slope": -1.0,
            }
    return {
        "groups": summary,
        "concentration": concentration,
        "readout": readout,
        "decision_rules": "LOG.md, Phase 4 Adaptation Plan, R1 and R2",
        "adaptation": "photonic (MerLin), not part of the original paper",
    }, records


def run_p11(params: dict, seed: int, device: str):
    """P11: trained photonic Fourier models vs beta_MNLS (E11 protocol)."""
    readout = params["readout"]
    records = []
    baselines = []
    torch_device = torch.device(device)
    logger.info("TRAINING_STARTED | experiment=p11 | device=%s", torch_device)
    for case in params["cases"]:
        encoding, n_photons, n_modes, M = (
            case["encoding"],
            case["n_photons"],
            case["n_modes"],
            case["M"],
        )
        _, _, omegas = photonic_spectrum(encoding, n_photons, n_modes)
        include_constant = True  # c_0 != 0 in general: O is not traceless
        for rep in range(params["repetitions"]):
            case_key = (encoding, n_photons, n_modes)
            dataset = overparameterised_dataset(
                params,
                seed,
                omegas,
                include_constant,
                M,
                ("p11", *case_key, M, rep),
            )
            base = {
                "readout": readout,
                "encoding": encoding,
                "n_photons": n_photons,
                "n_modes": n_modes,
                "M": M,
                "p": omegas.shape[0],
                "n_features": dataset["n_features"],
                "repetition": rep,
            }
            baseline_metrics, c_thm8 = classical_baselines(
                params, seed, ("p11", *case_key, rep), dataset, omegas, include_constant
            )
            baselines.append({**base, **baseline_metrics})
            logger.info(
                "EVALUATION_COMPLETED | p11 baselines | %s n=%d m=%d rep=%d | mnls_test_mse=%.3e",
                encoding,
                n_photons,
                n_modes,
                rep,
                baseline_metrics["B1_mnls_test_mse"],
            )
            X_t = torch.as_tensor(dataset["X_train"][:, 0], device=torch_device)
            y_t = torch.as_tensor(dataset["y_train"], device=torch_device)
            for init in params["inits"]:
                generator = torch.Generator().manual_seed(
                    int(
                        stream(seed, "model", "p11", *case_key, rep, init).integers(
                            2**62
                        )
                    )
                )
                model = photonic_merlin.PhotonicFourierModel(
                    encoding,
                    n_photons,
                    n_modes,
                    readout,
                    init=init,
                    init_scale=params["init_scale"],
                    generator=generator,
                ).to(torch_device)
                fit_started = time.perf_counter()
                fit = vqc.train_vqc(
                    model,
                    X_t,
                    y_t,
                    params["optimizer"],
                    params["lr"],
                    params["max_steps"],
                    params["target_mse"],
                    params["checkpoint_every"],
                    f"{encoding} n={n_photons} m={n_modes} rep={rep} init={init}",
                )
                record = {
                    **base,
                    "init": init,
                    "optimizer": params["optimizer"],
                    "lr": params["lr"],
                    "fit_seconds": time.perf_counter() - fit_started,
                    **trained_model_record(
                        model, fit, dataset, omegas, include_constant, params, c_thm8
                    ),
                }
                records.append(record)
                logger.info(
                    "EVALUATION_COMPLETED | p11 | %s n=%d m=%d rep=%d init=%s | interpolated=%s rel_distance=%.4f norm_ratio=%.4f",
                    encoding,
                    n_photons,
                    n_modes,
                    rep,
                    init,
                    fit["interpolated"],
                    record["rel_distance"],
                    record["norm_ratio"],
                )
    summary = _p11_summary(records, baselines, params["repetitions"])
    summary["readout"] = readout
    return summary, records + [{"baseline": True, **b} for b in baselines]


def _p11_summary(records, baselines, repetitions) -> dict:
    """Rule R3 on interpolating fits only (LOG.md, Phase 4 Adaptation Plan)."""
    mnls = {
        (b["encoding"], b["n_photons"], b["n_modes"], b["repetition"]): b
        for b in baselines
    }
    groups = {}
    for key, rows in _group(
        records, ("encoding", "n_photons", "n_modes", "init")
    ).items():
        interpolating = [r for r in rows if r["train_mse"] <= INTERPOLATION_MSE]
        group = {
            "n_runs": len(rows),
            "n_interpolated": len(interpolating),
            "eligible": len(interpolating) == repetitions,
            "train_mse_median": float(np.median([r["train_mse"] for r in rows])),
            "n_parameters": rows[0]["n_parameters"],
            "n_features": rows[0]["n_features"],
            "M": rows[0]["M"],
        }
        if interpolating:
            distances = np.array([r["rel_distance"] for r in interpolating])
            diffs = np.array(
                [
                    r["test_mse"]
                    - mnls[
                        (r["encoding"], r["n_photons"], r["n_modes"], r["repetition"])
                    ]["B1_mnls_test_mse"]
                    for r in interpolating
                ]
            )
            se = (
                float(diffs.std(ddof=1) / math.sqrt(len(diffs)))
                if len(diffs) > 1
                else float("nan")
            )
            group.update(
                rel_distance_median=float(np.median(distances)),
                rel_distance_range=[float(distances.min()), float(distances.max())],
                norm_ratio_min=float(min(r["norm_ratio"] for r in interpolating)),
                row_space_fraction_median=float(
                    np.median([r["row_space_fraction"] for r in interpolating])
                ),
                test_mse_diff_vs_mnls_mean=float(diffs.mean()),
                test_mse_diff_vs_mnls_se=se,
                closer_to_target_than_mnls=int(
                    sum(
                        r["rel_distance_to_target"]
                        < mnls[
                            (
                                r["encoding"],
                                r["n_photons"],
                                r["n_modes"],
                                r["repetition"],
                            )
                        ]["mnls_rel_distance_to_target"]
                        for r in interpolating
                    )
                ),
                e34_holds=int(
                    sum(
                        r["sup_gap_lower_bound"]
                        <= math.sqrt(max(r["norm"] ** 2 - r["mnls_norm"] ** 2, 0.0))
                        + 1e-9
                        for r in interpolating
                    )
                ),
                e35_holds=int(
                    sum(
                        r["norm_gap"] <= r["thm8_c"] * r["sup_gap_lower_bound"] + 1e-9
                        for r in interpolating
                    )
                ),
            )
            if group["eligible"]:
                group["far_from_mnls_rule"] = bool(
                    np.median(distances) > 0.1 and distances.min() > 0.05
                )
                group["worse_than_mnls_2se"] = bool(diffs.mean() > 2 * se)
        groups[",".join(map(str, key))] = group
    baseline_summary = {}
    for key, rows in _group(baselines, ("encoding", "n_photons", "n_modes")).items():
        metric_keys = [k for k in rows[0] if k.endswith("_test_mse")]
        baseline_summary[",".join(map(str, key))] = {
            k: analysis.mean_ci([r[k] for r in rows]) for k in metric_keys
        }
    return {
        "groups": groups,
        "baselines": baseline_summary,
        "interpolation_mse": INTERPOLATION_MSE,
        "decision_rule": "R3: on interpolating fits; far from MNLS if all repetitions interpolate, median rel_distance > 0.1 and min > 0.05",
        "adaptation": "photonic (MerLin), not part of the original paper",
    }


PHOTONIC_EXPERIMENTS = {
    "p5_photonic_random_norms": (run_p5, False),
    "p11_photonic_vs_mnls": (run_p11, True),
}
"""Experiment name -> (function, has iterative training)."""
