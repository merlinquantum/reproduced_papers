"""Experiments E1-E7 of arXiv:2605.24252 on the GoiEner substitute data.

Each experiment is ``fn(cfg, seed, device, data) -> (summary, records)``; records hold one
row per (unit, window, model, seed) with predictions and targets in kWh. The forecast
protocol (LOG.md, Phase 2 "Forecast protocol") is shared by every model of a comparison:
same customers, windows, train-window min-max scaling, horizons and selection budget.

* E3/E2 ``kqrc_benchmark``: KQRC-RM vs ESN-KRR (per customer and joint), RBF-KRR and
  ridge on raw lags, persistence; triplets; direct 5-hour forecasts from the last
  training hour.
* E4 ``kqrc_scaling``: KQRC-RM qubits per customer x with/without inter-stream coupling.
* E5/E6/E8 ``qgp_groups``: QGP vs LMC GP, shared-kernel classical GPs, persistence on the
  5-customer groups; one-step GP x_t -> x_{t+1}, rolled out 5 hours.
* E7 ``qgp_utility``: the same on 100 customers / 100 qubits (MPS), one fixed window.
* E1 ``kernel_diagnostics``: geometric difference and model complexity of the KQRC-RM
  encoding's fidelity kernel vs classical kernels.
"""

from __future__ import annotations

import logging
import math
import zlib

import numpy as np
import torch

from . import controls_classical, esn, gp, kqrc, qgp, readout
from . import data as data_mod

logger = logging.getLogger(__name__)


def _rng(seed: int, *keys) -> np.random.Generator:
    # zlib.crc32 is stable across processes (Python's str hash is salted per process).
    return np.random.default_rng([seed, *[zlib.crc32(str(k).encode()) for k in keys]])


def _torch_gen(seed: int, *keys) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(int(_rng(seed, *keys).integers(2**62)))
    return g


def _customer_columns(data, cfg, names, table) -> dict:
    index = data_mod.paper_index_map(data, cfg["dataset"])
    return {name: [index[i] for i in table[name]] for name in names}


def _errors(pred_kwh: np.ndarray, target_kwh: np.ndarray) -> dict:
    return {
        "mae": readout.mae(pred_kwh, target_kwh),
        "mse": readout.mse(pred_kwh, target_kwh),
        "abs_error_per_horizon": np.abs(pred_kwh - target_kwh).tolist(),
    }


# --------------------------------------------------------------------------- E3 / E2 / E4


def _kqrc_marginals(
    scaled: np.ndarray, window, params: dict, phi: float, seed_key, seed, device
) -> np.ndarray:
    k = params["kqrc"]
    start = max(0, window.start - int(params.get("warmup_hours", 0)))
    inputs = scaled[start : window.origin + 1]
    generator = torch.Generator(device=device)
    generator.manual_seed(int(_rng(seed, "kqrc", *seed_key).integers(2**62)))
    reservoir = kqrc.TrajectoryReservoir(
        n_streams=scaled.shape[1],
        n_qubits=int(k["n_qubits"]),
        phi=phi,
        angle_scale=float(k["angle_scale"]),
        coupling=k["coupling"],
        coupling_order=k["coupling_order"],
        intra=k["intra"],
        shots=int(k["shots"]),
        generator=generator,
        device=device,
        chunk=int(k.get("chunk", 1024)),
    )
    marginals = reservoir.run(inputs)
    full = np.full((scaled.shape[0], scaled.shape[1], int(k["n_qubits"])), np.nan)
    full[start : window.origin + 1] = marginals
    return full


def _readout_all(
    features_per_customer, scaled, window, params
) -> tuple[list, float, list]:
    """Fit the direct readout for each customer; returns predictions, mean LOO, selections."""
    preds, scores, selected = [], [], []
    for c in range(scaled.shape[1]):
        fit = readout.fit_predict_direct(
            features_per_customer[c],
            scaled[:, c],
            window.start,
            window.origin,
            int(params["horizons"]),
            params["readout_grid"],
            kernel=params.get("kernel", "rbf"),
        )
        preds.append(fit["predictions"])
        scores.append(fit["loo_mse"])
        selected.append(fit["selected"])
    return preds, float(np.mean(scores)), selected


def _pkqrc_marginals(
    scaled: np.ndarray, window, params: dict, phi: float, seed_key, seed, device
) -> np.ndarray:
    """MerLin adaptation (PKQRC): shot-averaged photon number per mode / n, (T, S, m)."""
    from . import kqrc_merlin  # MerLin is imported only when the adaptation runs

    k = params["pkqrc"]
    start = max(0, window.start - int(params.get("warmup_hours", 0)))
    inputs = scaled[start : window.origin + 1]
    generator = torch.Generator(device=device)
    generator.manual_seed(int(_rng(seed, "pkqrc", *seed_key).integers(2**62)))
    # The frozen meshes depend on the model seed only (one fixed device per seed),
    # as KQRC-RM's circuit is the same for every triplet and window.
    model_seed = seed_key[-2]
    mesh_seed = int(_rng(seed, "pkqrc_mesh", model_seed).integers(2**31 - 3))
    reservoir = kqrc_merlin.FeedforwardPhotonicReservoir(
        n_streams=scaled.shape[1],
        n_modes=int(k["n_modes"]),
        n_photons=int(k["n_photons"]),
        phi=phi,
        angle_scale=float(k["angle_scale"]),
        coupling=k["coupling"],
        shots=int(k["shots"]),
        generator=generator,
        mesh_seed=mesh_seed,
        device=device,
    )
    marginals = reservoir.run(inputs)
    full = np.full((scaled.shape[0], scaled.shape[1], int(k["n_modes"])), np.nan)
    full[start : window.origin + 1] = marginals
    return full


def _sbr_marginals(
    scaled: np.ndarray, window, params: dict, gain: float, seed_key, seed, device
) -> np.ndarray:
    """Phase 5 control: stochastic binary reservoir unit marginals, (T, S, n)."""
    k = params["sbr"]
    start = max(0, window.start - int(params.get("warmup_hours", 0)))
    inputs = scaled[start : window.origin + 1]
    generator = torch.Generator(device=device)
    generator.manual_seed(int(_rng(seed, "sbr", *seed_key).integers(2**62)))
    # Weights depend on the model seed only (one fixed reservoir per seed), like KQRC-RM's
    # circuit and the PKQRC meshes.
    model_seed = seed_key[-2]
    reservoir = controls_classical.StochasticBinaryReservoir(
        n_streams=scaled.shape[1],
        n_units=int(k["n_units"]),
        gain=gain,
        coupling=k["coupling"],
        shots=int(k["shots"]),
        weight_rng=_rng(seed, "sbr_weights", model_seed),
        generator=generator,
        device=device,
    )
    marginals = reservoir.run(inputs)
    full = np.full((scaled.shape[0], scaled.shape[1], int(k["n_units"])), np.nan)
    full[start : window.origin + 1] = marginals
    return full


# Reservoir block -> (marginals function, name of its LOO-selected grid).
_RESERVOIRS = {
    "kqrc": (_kqrc_marginals, "phi_grid"),
    "pkqrc": (_pkqrc_marginals, "phi_grid"),
    "sbr": (_sbr_marginals, "gain_grid"),
}


def _kqrc_forecast(scaled, window, params, seed_key, seed, device, block="kqrc"):
    """A shot-averaged reservoir (KQRC-RM; its photonic adaptation ``"pkqrc"``; the classical
    control ``"sbr"``) with its grid value chosen by training-window LOO; returns
    per-customer predictions."""
    marginals_fn, grid_key = _RESERVOIRS[block]
    best = None
    S = scaled.shape[1]
    for phi in params[block][grid_key]:
        marg = marginals_fn(
            scaled, window, params, float(phi), (*seed_key, phi), seed, device
        )
        if params[block]["readout_mode"] == "stacked":
            feats = [kqrc.reservoir_features(marg)] * S
        elif params[block]["readout_mode"] == "per_series":
            feats = [kqrc.reservoir_features(marg, [c]) for c in range(S)]
        else:
            raise ValueError("readout_mode must be 'stacked' or 'per_series'")
        preds, score, selected = _readout_all(feats, scaled, window, params)
        if best is None or score < best[1]:
            best = (preds, score, selected, float(phi))
    grid_name = grid_key.removesuffix("_grid")
    return best[0], {grid_name: best[3], "readout": best[2], "loo_mse": best[1]}


def _esn_forecast(scaled, window, params, joint, seed_key, seed):
    grid = params["esn"]
    S = scaled.shape[1]
    start = max(0, window.start - int(params.get("warmup_hours", 0)))
    best = None
    for size in grid["sizes"]:
        for radius in grid["spectral_radii"]:
            for leak in grid["leaks"]:
                feats = []
                if joint:
                    states = np.full((scaled.shape[0], size), np.nan)
                    states[start : window.origin + 1] = esn.esn_states(
                        scaled[start : window.origin + 1],
                        size,
                        radius,
                        leak,
                        float(grid["input_scale"]),
                        _rng(seed, "esn", *seed_key, size, radius, leak),
                    )
                    feats = [states] * S
                else:
                    for c in range(S):
                        states = np.full((scaled.shape[0], size), np.nan)
                        states[start : window.origin + 1] = esn.esn_states(
                            scaled[start : window.origin + 1, c : c + 1],
                            size,
                            radius,
                            leak,
                            float(grid["input_scale"]),
                            _rng(seed, "esn", *seed_key, c, size, radius, leak),
                        )
                        feats.append(states)
                preds, score, selected = _readout_all(feats, scaled, window, params)
                if best is None or score < best[1]:
                    best = (
                        preds,
                        score,
                        selected,
                        {"size": size, "spectral_radius": radius, "leak": leak},
                    )
    return best[0], {"esn": best[3], "readout": best[2], "loo_mse": best[1]}


def _lag_forecast(scaled, window, params, kernel):
    S = scaled.shape[1]
    feats = [esn.lag_features(scaled)] * S
    local = dict(params, kernel=kernel)
    preds, score, selected = _readout_all(feats, scaled, window, local)
    return preds, {"readout": selected, "loo_mse": score}


def kqrc_benchmark(cfg, seed, device, data):
    """E3 (and E2 per horizon): KQRC-RM vs classical reservoirs and controls on triplets."""
    params = cfg["params"]["kqrc_benchmark"]
    triplets = _customer_columns(data, cfg, params["triplets"], data_mod.KQRC_TRIPLETS)
    windows = data_mod.forecast_windows(data, cfg["protocol"])
    H = int(params["horizons"])
    records = []
    logger.info(
        "TRAINING_STARTED | experiment=kqrc_benchmark | triplets=%s | windows=%d | models=%s",
        params["triplets"],
        len(windows),
        params["models"],
    )
    for name, columns in triplets.items():
        series = data.values[:, columns]
        for w_index, window in enumerate(windows):
            scaler = data_mod.MinMaxScaler.fit(series[window.train])
            scaled = scaler.transform(series)
            target = series[window.test]
            for model in params["models"]:
                seeds = (
                    params["seeds"]
                    if model
                    in (
                        "kqrc_rm",
                        "pkqrc_merlin",
                        "sbr_krr",
                        "esn_krr",
                        "esn_krr_joint",
                    )
                    else [None]
                )
                for model_seed in seeds:
                    key = (name, w_index, model_seed)
                    if model == "kqrc_rm":
                        preds, info = _kqrc_forecast(
                            scaled, window, params, key, seed, device
                        )
                    elif model == "pkqrc_merlin":
                        preds, info = _kqrc_forecast(
                            scaled, window, params, key, seed, device, block="pkqrc"
                        )
                    elif model == "sbr_krr":
                        preds, info = _kqrc_forecast(
                            scaled, window, params, key, seed, device, block="sbr"
                        )
                    elif model == "moving_average":
                        fits = [
                            controls_classical.moving_average_forecast(
                                scaled[:, c],
                                window.start,
                                window.origin,
                                H,
                                params["readout_grid"]["window_lengths"],
                            )
                            for c in range(len(columns))
                        ]
                        preds = [f["predictions"] for f in fits]
                        info = {"selected": [f["selected"] for f in fits]}
                    elif model == "esn_krr":
                        preds, info = _esn_forecast(
                            scaled, window, params, False, key, seed
                        )
                    elif model == "esn_krr_joint":
                        preds, info = _esn_forecast(
                            scaled, window, params, True, key, seed
                        )
                    elif model == "rbf_krr_lag":
                        preds, info = _lag_forecast(scaled, window, params, "rbf")
                    elif model == "ridge_lag":
                        preds, info = _lag_forecast(scaled, window, params, "linear")
                    elif model == "persistence":
                        preds = [
                            esn.persistence(scaled[:, c], window.origin, H)
                            for c in range(len(columns))
                        ]
                        info = {}
                    else:
                        raise ValueError(f"unknown model {model!r}")
                    pred_kwh = scaler.inverse(np.stack(preds, axis=1))
                    for c, column in enumerate(columns):
                        records.append(
                            {
                                "experiment": "kqrc_benchmark",
                                "triplet": name,
                                "window": w_index,
                                "window_start": data.timestamps[window.start],
                                "model": model,
                                "model_seed": model_seed,
                                "customer_index": data_mod.KQRC_TRIPLETS[name][c],
                                "customer_id": data.ids[column],
                                "prediction_kwh": pred_kwh[:, c].tolist(),
                                "target_kwh": target[:, c].tolist(),
                                **_errors(pred_kwh[:, c], target[:, c]),
                                "info": info if c == 0 else None,
                            }
                        )
                    logger.info(
                        "TRAIN_FIT_COMPLETED | triplet=%s | window=%d | model=%s | seed=%s | mean_mae_kwh=%.4f",
                        name,
                        w_index,
                        model,
                        model_seed,
                        np.mean([r["mae"] for r in records[-len(columns) :]]),
                    )
    summary = _summarize(records, ("triplet", "model"))
    logger.info(
        "EVALUATION_COMPLETED | experiment=kqrc_benchmark | records=%d", len(records)
    )
    return summary, records


def kqrc_scaling(cfg, seed, device, data):
    """E4: KQRC-RM error vs qubits per customer, with and without inter-stream coupling."""
    params = cfg["params"]["kqrc_scaling"]
    columns = _customer_columns(data, cfg, [params["triplet"]], data_mod.KQRC_TRIPLETS)[
        params["triplet"]
    ]
    windows = data_mod.forecast_windows(data, cfg["protocol"])
    series = data.values[:, columns]
    records = []
    logger.info(
        "TRAINING_STARTED | experiment=kqrc_scaling | n_qubits=%s | couplings=%s",
        params["n_qubits_list"],
        params["couplings"],
    )
    for n_qubits in params["n_qubits_list"]:
        for coupling in params["couplings"]:
            local = dict(
                params, kqrc=dict(params["kqrc"], n_qubits=n_qubits, coupling=coupling)
            )
            for w_index, window in enumerate(windows):
                scaler = data_mod.MinMaxScaler.fit(series[window.train])
                scaled = scaler.transform(series)
                target = series[window.test]
                for model_seed in params["seeds"]:
                    preds, info = _kqrc_forecast(
                        scaled,
                        window,
                        local,
                        (n_qubits, coupling, w_index, model_seed),
                        seed,
                        device,
                    )
                    pred_kwh = scaler.inverse(np.stack(preds, axis=1))
                    rel = float(
                        np.mean(np.abs(pred_kwh - target)) / np.mean(np.abs(target))
                    )
                    records.append(
                        {
                            "experiment": "kqrc_scaling",
                            "n_qubits": n_qubits,
                            "coupling": coupling,
                            "window": w_index,
                            "model_seed": model_seed,
                            "relative_error": rel,
                            "mae": readout.mae(pred_kwh, target),
                            "prediction_kwh": pred_kwh.tolist(),
                            "target_kwh": target.tolist(),
                            "info": info,
                        }
                    )
                    logger.info(
                        "TRAIN_FIT_COMPLETED | n_qubits=%d | coupling=%s | window=%d | seed=%s | rel_error=%.4f",
                        n_qubits,
                        coupling,
                        w_index,
                        model_seed,
                        rel,
                    )
    summary = {}
    for n_qubits in params["n_qubits_list"]:
        for coupling in params["couplings"]:
            vals = [
                r["relative_error"]
                for r in records
                if r["n_qubits"] == n_qubits and r["coupling"] == coupling
            ]
            summary[f"{coupling},{n_qubits}"] = {
                "mean_relative_error": float(np.mean(vals)),
                "n": len(vals),
                "se": float(np.std(vals, ddof=1) / math.sqrt(len(vals)))
                if len(vals) > 1
                else None,
            }
    logger.info(
        "EVALUATION_COMPLETED | experiment=kqrc_scaling | records=%d", len(records)
    )
    return {"groups": summary}, records


def pkqrc_scaling(cfg, seed, device, data):
    """E4 analogue for the MerLin adaptation: relative error vs (modes, photons) and coupling."""
    params = cfg["params"]["pkqrc_scaling"]
    columns = _customer_columns(data, cfg, [params["triplet"]], data_mod.KQRC_TRIPLETS)[
        params["triplet"]
    ]
    windows = data_mod.forecast_windows(data, cfg["protocol"])
    series = data.values[:, columns]
    records = []
    logger.info(
        "TRAINING_STARTED | experiment=pkqrc_scaling | modes_photons=%s | couplings=%s",
        params["modes_photons"],
        params["couplings"],
    )
    for n_modes, n_photons in params["modes_photons"]:
        for coupling in params["couplings"]:
            local = dict(
                params,
                pkqrc=dict(
                    params["pkqrc"],
                    n_modes=n_modes,
                    n_photons=n_photons,
                    coupling=coupling,
                ),
            )
            for w_index, window in enumerate(windows):
                scaler = data_mod.MinMaxScaler.fit(series[window.train])
                scaled = scaler.transform(series)
                target = series[window.test]
                for model_seed in params["seeds"]:
                    preds, info = _kqrc_forecast(
                        scaled,
                        window,
                        local,
                        (n_modes, n_photons, coupling, w_index, model_seed),
                        seed,
                        device,
                        block="pkqrc",
                    )
                    pred_kwh = scaler.inverse(np.stack(preds, axis=1))
                    rel = float(
                        np.mean(np.abs(pred_kwh - target)) / np.mean(np.abs(target))
                    )
                    records.append(
                        {
                            "experiment": "pkqrc_scaling",
                            "n_modes": n_modes,
                            "n_photons": n_photons,
                            "n_qubits": f"{n_modes}m{n_photons}p",
                            "coupling": coupling,
                            "window": w_index,
                            "model_seed": model_seed,
                            "relative_error": rel,
                            "mae": readout.mae(pred_kwh, target),
                            "prediction_kwh": pred_kwh.tolist(),
                            "target_kwh": target.tolist(),
                            "info": info,
                        }
                    )
                    logger.info(
                        "TRAIN_FIT_COMPLETED | modes=%d | photons=%d | coupling=%s | window=%d | seed=%s | rel_error=%.4f",
                        n_modes,
                        n_photons,
                        coupling,
                        w_index,
                        model_seed,
                        rel,
                    )
    summary = {}
    for n_modes, n_photons in params["modes_photons"]:
        for coupling in params["couplings"]:
            vals = [
                r["relative_error"]
                for r in records
                if (r["n_modes"], r["n_photons"], r["coupling"])
                == (n_modes, n_photons, coupling)
            ]
            summary[f"{coupling},{n_modes}m{n_photons}p"] = {
                "mean_relative_error": float(np.mean(vals)),
                "n": len(vals),
                "se": float(np.std(vals, ddof=1) / math.sqrt(len(vals)))
                if len(vals) > 1
                else None,
            }
    logger.info(
        "EVALUATION_COMPLETED | experiment=pkqrc_scaling | records=%d", len(records)
    )
    return {"groups": summary}, records


# --------------------------------------------------------------------------- E5-E8 (QGP)


def _gp_rollout(predict_one, x_last: np.ndarray, horizons: int):
    """Recursive multi-step forecast: feed each mean prediction back as the next input."""
    means, variances, x = [], [], x_last.copy()
    for _ in range(horizons):
        mean, var = predict_one(x)
        means.append(mean)
        variances.append(var)
        x = mean
    return np.stack(means), np.stack(variances)


def _gp_multistep(fit, scaled, window, params, seed_key, label):
    """Multi-step GP forecast from the origin with the configured strategy.

    ``fit(X, Y, seed_key, label) -> (predict_one, info)`` fits one GP on training pairs.

    * ``"recursive"`` (default, LOG.md Phase 2 protocol): one GP x_t -> x_{t+1}, rolled
      out by feeding each mean prediction back.
    * ``"direct"`` (ambiguity variant, LOG.md Phase 3): one GP x_t -> x_{t+h} per horizon h,
      each evaluated at the origin. The paper does not say how it forecasts 5 hours.
    """
    strategy = params.get("strategy", "recursive")
    train = scaled[window.train]
    H = int(params["horizons"])
    if strategy == "recursive":
        predict_one, info = fit(train[:-1], train[1:], seed_key, label)
        means, variances = _gp_rollout(predict_one, scaled[window.origin], H)
        return means, variances, info
    if strategy != "direct":
        raise ValueError("strategy must be 'recursive' or 'direct'")
    means, variances, infos = [], [], []
    for h in range(1, H + 1):
        predict_one, info_h = fit(
            train[:-h], train[h:], (*seed_key, "h", h), f"{label} | h={h}"
        )
        mean, var = predict_one(scaled[window.origin])
        means.append(mean)
        variances.append(var)
        infos.append(info_h)
    info = dict(infos[0])
    if "theta_grad_max_abs" in info:
        info["theta_grad_max_abs"] = max(i["theta_grad_max_abs"] for i in infos)
    info["strategy"] = "direct"
    info["per_horizon_nll"] = [i["nll"] for i in infos]
    return np.stack(means), np.stack(variances), info


def _qgp_fit(params, seed):
    """Return ``fit(X, Y, seed_key, label)`` for the QGP of Eqs. 14-20."""
    q = params["qgp"]
    angle = float(q["angle_scale"])

    def fit(X, Y, seed_key, label):
        mean_y = Y.mean(0)
        rdm_x, pairs = qgp.pair_rdms(angle * X, q["pairs"], q["simulator"])
        rdm_x = torch.as_tensor(rdm_x)
        Yt = torch.as_tensor(Y - mean_y)
        best = None
        for lr in q["lr_grid"]:
            gen = _torch_gen(seed, "qgp_theta", *seed_key, lr)
            theta = (
                2 * math.pi * torch.rand(X.shape[1], generator=gen, dtype=torch.float64)
            ).requires_grad_(True)
            log_noise = torch.tensor(
                math.log(0.1), dtype=torch.float64, requires_grad=True
            )
            params_t = {"theta": theta, "log_noise": log_noise}

            def loss(params_t=params_t):
                r = qgp.rotate_rdms(rdm_x, params_t["theta"], pairs)
                return gp.negative_log_likelihood(
                    qgp.projected_kernel(r, r), Yt, torch.exp(params_t["log_noise"])
                )

            history = gp.fit_hyperparameters(
                loss,
                params_t,
                int(q["iterations"]),
                float(lr),
                f"{label} | qgp | lr={lr}",
            )
            if best is None or history[-1] < best["nll"]:
                best = {
                    "theta": theta.detach().clone(),
                    "log_noise": log_noise.detach().clone(),
                    "nll": history[-1],
                    "history": history,
                    "lr": float(lr),
                }
        theta_grad = _theta_gradient(rdm_x, pairs, best, Yt)
        r_train = qgp.rotate_rdms(rdm_x, best["theta"], pairs)
        K = qgp.projected_kernel(r_train, r_train)

        def predict_one(x):
            r = qgp.rotate_rdms(
                torch.as_tensor(
                    qgp.pair_rdms(angle * x[None, :], q["pairs"], q["simulator"])[0]
                ),
                best["theta"],
                pairs,
            )
            Ks = qgp.projected_kernel(r, r_train)
            kss = qgp.projected_kernel(r, r).diagonal()
            mean, var = gp.predict(K, Ks, kss, Yt, torch.exp(best["log_noise"]))
            return gp.to_numpy(mean)[0] + mean_y, float(gp.to_numpy(var)[0])

        info = {
            "nll": best["nll"],
            "lr": best["lr"],
            "noise": float(torch.exp(best["log_noise"])),
            "theta_grad_max_abs": theta_grad,
            "nll_history": best["history"],
        }
        return predict_one, info

    return fit


def _pqgp_fit(params, seed):
    """Return ``fit(X, Y, seed_key, label)`` for the MerLin projected-kernel GP (PQGP)."""
    from . import qgp_merlin  # MerLin is imported only when the adaptation runs

    q = params["pqgp"]

    def fit(X, Y, seed_key, label):
        mean_y = Y.mean(0)
        Yt = torch.as_tensor(Y - mean_y)
        best = None
        for lr in q["lr_grid"]:
            gen = _torch_gen(seed, "pqgp_theta", *seed_key, lr)
            kernel = qgp_merlin.PhotonicProjectedKernel(
                X.shape[1], int(q["n_photons"]), float(q["angle_scale"]), gen
            )
            log_noise = torch.tensor(
                math.log(0.1), dtype=torch.float64, requires_grad=True
            )
            params_t = {
                f"phase_{i}": p for i, p in enumerate(kernel.layer.parameters())
            }
            params_t["log_noise"] = log_noise

            def loss(kernel=kernel, log_noise=log_noise):
                r = kernel.rdms(torch.as_tensor(X))
                return gp.negative_log_likelihood(
                    qgp_merlin.projected_kernel(r, r), Yt, torch.exp(log_noise)
                )

            history = gp.fit_hyperparameters(
                loss,
                params_t,
                int(q["iterations"]),
                float(lr),
                f"{label} | pqgp | lr={lr}",
            )
            if best is None or history[-1] < best["nll"]:
                best = {
                    "kernel": kernel,
                    "log_noise": log_noise.detach().clone(),
                    "nll": history[-1],
                    "history": history,
                    "lr": float(lr),
                }
        kernel = best["kernel"]
        noise = torch.exp(best["log_noise"])
        for p in kernel.layer.parameters():
            p.grad = None
        r_train = kernel.rdms(torch.as_tensor(X))
        nll = gp.negative_log_likelihood(
            qgp_merlin.projected_kernel(r_train, r_train), Yt, noise
        )
        grads = torch.autograd.grad(nll, list(kernel.layer.parameters()))
        theta_grad = max(float(g.abs().max()) for g in grads)
        with torch.no_grad():
            r_train = kernel.rdms(torch.as_tensor(X))
            K = qgp_merlin.projected_kernel(r_train, r_train)

        def predict_one(x):
            with torch.no_grad():
                r = kernel.rdms(torch.as_tensor(x[None, :]))
                Ks = qgp_merlin.projected_kernel(r, r_train)
                kss = qgp_merlin.projected_kernel(r, r).diagonal()
                mean, var = gp.predict(K, Ks, kss, Yt, noise)
            return gp.to_numpy(mean)[0] + mean_y, float(gp.to_numpy(var)[0])

        info = {
            "nll": best["nll"],
            "lr": best["lr"],
            "noise": float(noise),
            "theta_grad_max_abs": theta_grad,
            "nll_history": best["history"],
        }
        return predict_one, info

    return fit


def _theta_gradient(rdm_x, pairs, best, Yt) -> float:
    """max |dNLL/dtheta| at the fitted point (0 up to rounding: the kernel is theta-invariant)."""
    theta = best["theta"].clone().requires_grad_(True)
    r = qgp.rotate_rdms(rdm_x, theta, pairs)
    nll = gp.negative_log_likelihood(
        qgp.projected_kernel(r, r), Yt, torch.exp(best["log_noise"])
    )
    (grad,) = torch.autograd.grad(nll, theta)
    return float(grad.abs().max())


def _classical_gp_fit(model, params, seed):
    """Return ``fit(X, Y, seed_key, label)`` for an LMC or shared-kernel classical GP."""
    c = params["classical_gp"]

    def fit(X_np, Y, seed_key, label):
        X = torch.as_tensor(X_np)
        mean_y = Y.mean(0)
        Yt = torch.as_tensor(Y - mean_y)
        gen = _torch_gen(seed, "gp", model, *seed_key)
        if model == "gp_lmc":
            fitted = gp.fit_lmc_gp(
                X,
                Yt,
                int(c["lmc_rank"]),
                int(c["iterations"]),
                float(c["lr"]),
                int(c["restarts"]),
                gen,
                f"{label} | {model}",
            )

            def predict_one(x):
                mean, var = gp.predict_lmc_gp(
                    fitted, X, Yt, torch.as_tensor(x[None, :])
                )
                return gp.to_numpy(mean)[0] + mean_y, float(gp.to_numpy(var)[0].mean())
        else:
            kernel = model.removeprefix("gp_")
            fitted = gp.fit_classical_gp(
                kernel,
                X,
                Yt,
                int(c["iterations"]),
                float(c["lr"]),
                int(c["restarts"]),
                gen,
                f"{label} | {model}",
            )

            def predict_one(x):
                mean, var = gp.predict_classical_gp(
                    kernel, fitted, X, Yt, torch.as_tensor(x[None, :])
                )
                return gp.to_numpy(mean)[0] + mean_y, float(gp.to_numpy(var)[0])

        return predict_one, {"nll": fitted["nll"]}

    return fit


def _qgp_comparison(cfg, seed, data, experiment, groups: dict, windows, params):
    H = int(params["horizons"])
    records = []
    for name, columns in groups.items():
        series = data.values[:, columns]
        for w_index, window in enumerate(windows):
            scaler = data_mod.MinMaxScaler.fit(series[window.train])
            scaled = scaler.transform(series)
            target = series[window.test]
            for model in params["models"]:
                seeds = params["seeds"] if model in ("qgp", "pqgp_merlin") else [None]
                for model_seed in seeds:
                    label = f"group={name} | window={w_index} | seed={model_seed}"
                    if model == "qgp":
                        means, variances, info = _gp_multistep(
                            _qgp_fit(params, seed),
                            scaled,
                            window,
                            params,
                            (name, w_index, model_seed),
                            label,
                        )
                    elif model == "pqgp_merlin":
                        means, variances, info = _gp_multistep(
                            _pqgp_fit(params, seed),
                            scaled,
                            window,
                            params,
                            (name, w_index, model_seed),
                            label,
                        )
                    elif model.startswith("gp_"):
                        means, variances, info = _gp_multistep(
                            _classical_gp_fit(model, params, seed),
                            scaled,
                            window,
                            params,
                            (name, w_index),
                            label,
                        )
                    elif model == "persistence":
                        means = np.tile(scaled[window.origin], (H, 1))
                        variances, info = np.zeros(H), {}
                    else:
                        raise ValueError(f"unknown model {model!r}")
                    pred_kwh = scaler.inverse(means)
                    for c, column in enumerate(columns):
                        records.append(
                            {
                                "experiment": experiment,
                                "group": name,
                                "window": w_index,
                                "window_start": data.timestamps[window.start],
                                "model": model,
                                "model_seed": model_seed,
                                "customer_position": c,
                                "customer_id": data.ids[column],
                                "prediction_kwh": pred_kwh[:, c].tolist(),
                                "target_kwh": target[:, c].tolist(),
                                "predictive_variance_scaled": np.asarray(variances)
                                .reshape(H, -1)
                                .mean(1)
                                .tolist(),
                                **_errors(pred_kwh[:, c], target[:, c]),
                                "info": info if c == 0 else None,
                            }
                        )
                    logger.info(
                        "TRAIN_FIT_COMPLETED | group=%s | window=%d | model=%s | seed=%s | mean_mae_kwh=%.4f",
                        name,
                        w_index,
                        model,
                        model_seed,
                        np.mean([r["mae"] for r in records[-len(columns) :]]),
                    )
    return records


def qgp_groups(cfg, seed, device, data):
    """E5, E6, E8: QGP vs classical GPs and persistence on the 5-customer groups."""
    params = cfg["params"]["qgp_groups"]
    groups = _customer_columns(data, cfg, params["groups"], data_mod.QGP_GROUPS)
    windows = data_mod.forecast_windows(data, cfg["protocol"])
    logger.info(
        "TRAINING_STARTED | experiment=qgp_groups | groups=%s | windows=%d | models=%s",
        params["groups"],
        len(windows),
        params["models"],
    )
    records = _qgp_comparison(cfg, seed, data, "qgp_groups", groups, windows, params)
    logger.info(
        "EVALUATION_COMPLETED | experiment=qgp_groups | records=%d", len(records)
    )
    return _summarize(records, ("group", "model")), records


def qgp_utility(cfg, seed, device, data):
    """E7 (simulated analogue): QGP on 100 customers / 100 qubits with one fixed window."""
    params = cfg["params"]["qgp_utility"]
    columns = list(range(int(params["n_customers"])))
    windows = data_mod.forecast_windows(data, cfg["protocol"])
    logger.info(
        "TRAINING_STARTED | experiment=qgp_utility | customers=%d | windows=%d | models=%s",
        len(columns),
        len(windows),
        params["models"],
    )
    records = _qgp_comparison(
        cfg, seed, data, "qgp_utility", {"utility": columns}, windows, params
    )
    summary = _summarize(records, ("group", "model"))
    tiers = {}
    for model in params["models"]:
        maes = np.array([r["mae"] for r in records if r["model"] == model])
        low, high = params["tier_thresholds_kwh"]
        tiers[model] = {
            "low_share": float(np.mean(maes < low)),
            "medium_share": float(np.mean((maes >= low) & (maes <= high))),
            "high_share": float(np.mean(maes > high)),
            "n": int(maes.size),
        }
    summary["tiers"] = tiers
    logger.info(
        "EVALUATION_COMPLETED | experiment=qgp_utility | records=%d", len(records)
    )
    return summary, records


# --------------------------------------------------------------------------- E1


def _fidelity_kernel(
    X: np.ndarray, n_qubits: int, phi: float, angle_scale: float
) -> np.ndarray:
    """prod_s |<psi_s(x)|psi_s(x')>|^2 with psi_s = U_enc^(s)(x_s)|0..0> (KQRC-RM encoding)."""
    unitary = kqrc.StreamUnitary(n_qubits, phi, angle_scale, "none", "cpu")
    K = np.ones((len(X), len(X)))
    zeros = torch.zeros(len(X), n_qubits, dtype=torch.long)
    for s in range(X.shape[1]):
        states = unitary.apply_to_basis(zeros, torch.as_tensor(X[:, s])).numpy()
        K *= np.abs(states.conj() @ states.T) ** 2
    return K


def _classical_kernel_matrix(name: str, X: np.ndarray) -> np.ndarray:
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    med = np.median(d2[d2 > 0])
    if name == "rbf":
        return np.exp(-d2 / med)
    if name == "laplacian":
        return np.exp(-np.sqrt(d2) / np.sqrt(med))
    if name == "rq":
        return (1 + d2 / (2 * med)) ** -1.0
    if name == "matern52":
        r = np.sqrt(5 * d2 / med)
        return (1 + r + r**2 / 3) * np.exp(-r)
    raise ValueError(f"unknown kernel {name!r}")


def _normalize(K: np.ndarray) -> np.ndarray:
    return K * len(K) / np.trace(K)


def geometric_difference(K_C: np.ndarray, K_Q: np.ndarray, reg: float) -> float:
    """g(K_C || K_Q) = sqrt(|| sqrt(K_Q) (K_C + reg I)^-1 sqrt(K_Q) ||_inf) (Eq. 22)."""
    w, v = np.linalg.eigh(K_Q)
    sq = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
    M = sq @ np.linalg.solve(K_C + reg * np.eye(len(K_C)), sq)
    return float(np.sqrt(np.max(np.abs(np.linalg.eigvalsh((M + M.T) / 2)))))


def model_complexity(K: np.ndarray, y: np.ndarray, reg: float) -> float:
    """kappa = y^T (K + reg I)^-1 y (Eq. 23, regularized)."""
    return float(y @ np.linalg.solve(K + reg * np.eye(len(K)), y))


def kernel_diagnostics(cfg, seed, device, data):
    """E1: g_CQ and kappa as functions of N (declared training-set construction, LOG.md)."""
    params = cfg["params"]["kernel_diagnostics"]
    columns = _customer_columns(data, cfg, [params["triplet"]], data_mod.KQRC_TRIPLETS)[
        params["triplet"]
    ]
    stop = data.index_of(cfg["dataset"]["selection_end"]) + 1
    series = data.values[:stop, columns]
    records = []
    logger.info(
        "TRAINING_STARTED | experiment=kernel_diagnostics | N=%s | iterations=%d",
        params["n_list"],
        params["iterations"],
    )
    rng = _rng(seed, "e1")
    for iteration in range(int(params["iterations"])):
        for N in params["n_list"]:
            start = int(rng.integers(0, len(series) - N - 1))
            block = series[start : start + N + 1]
            scaler = data_mod.MinMaxScaler.fit(block[:N])
            scaled = scaler.transform(block)
            X, y = scaled[:N], scaled[1 : N + 1, 0] - scaled[1 : N + 1, 0].mean()
            K_Q = _normalize(
                _fidelity_kernel(
                    X,
                    int(params["n_qubits"]),
                    float(params["phi"]),
                    float(params["angle_scale"]),
                )
            )
            row = {
                "experiment": "kernel_diagnostics",
                "iteration": iteration,
                "N": N,
                "kappa_Q": model_complexity(K_Q, y, float(params["reg"])),
            }
            for name in params["classical_kernels"]:
                K_C = _normalize(_classical_kernel_matrix(name, X))
                row[f"g_CQ_{name}"] = geometric_difference(
                    K_C, K_Q, float(params["reg"])
                )
                row[f"kappa_{name}"] = model_complexity(K_C, y, float(params["reg"]))
            records.append(row)
        logger.info(
            "TRAIN_ITERATION_COMPLETED | kernel_diagnostics | iteration=%d/%d",
            iteration + 1,
            params["iterations"],
        )
    summary = {}
    for N in params["n_list"]:
        rows = [r for r in records if r["N"] == N]
        summary[str(N)] = {
            k: float(np.mean([r[k] for r in rows]))
            for k in rows[0]
            if k.startswith(("g_CQ", "kappa"))
        }
    logger.info(
        "EVALUATION_COMPLETED | experiment=kernel_diagnostics | records=%d",
        len(records),
    )
    return {"by_N": summary}, records


# --------------------------------------------------------------------------- summaries


def _summarize(records: list, keys: tuple) -> dict:
    """Mean MAE/MSE per (keys) over customers x windows x seeds, with SE."""
    groups = {}
    for r in records:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = {}
    for key, rows in groups.items():
        maes = np.array([r["mae"] for r in rows])
        out[",".join(map(str, key))] = {
            "mean_mae_kwh": float(maes.mean()),
            "se_mae_kwh": float(maes.std(ddof=1) / math.sqrt(len(maes)))
            if len(maes) > 1
            else None,
            "mean_mse_kwh2": float(np.mean([r["mse"] for r in rows])),
            "n": len(rows),
        }
    return {"groups": out}


EXPERIMENTS = {
    "kqrc_benchmark": kqrc_benchmark,
    "kqrc_scaling": kqrc_scaling,
    "pkqrc_scaling": pkqrc_scaling,
    "qgp_groups": qgp_groups,
    "qgp_utility": qgp_utility,
    "kernel_diagnostics": kernel_diagnostics,
}
