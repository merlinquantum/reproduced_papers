"""Phase 3 gap diagnostics (not evidence for any claim by itself).

Run from the repository root::

    python papers/kqrc_qgp_energy_forecasting/utils/diagnose_gaps.py \
        --e3-run papers/kqrc_qgp_energy_forecasting/outdir/run_20261209-125146 \
        --out papers/kqrc_qgp_energy_forecasting/results/gap_diagnostics.json

Three questions, all on the protocol and fits of the evidence runs:

1. QGP vs classical GP: is QGP underfitting (in-sample and LOO one-step error) and how
   discriminative is its fixed-bandwidth projected kernel? Compared with the GP with a
   shared, fitted RBF kernel on the same pairs.
2. Data difficulty: how hard are our customers relative to the paper's (persistence MAE,
   relative error, coefficient of variation over forecast hours)?
3. KQRC-RM forecast level: what level does the (almost flat) KQRC-RM forecast sit at,
   relative to the training-window mean and the recent hours?
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch

PAPER_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPER_DIR.parents[1]))  # repository root
sys.path.insert(0, str(PAPER_DIR.parent))  # papers/

from kqrc_qgp_energy_forecasting.lib import data, experiments, gp, qgp  # noqa: E402

from runtime_lib.config import load_config  # noqa: E402

logger = logging.getLogger("diagnose_gaps")


def _loo_mae(K: np.ndarray, Y: np.ndarray) -> float:
    """Closed-form GP LOO mean residuals: r_i = [K^-1 y]_i / [K^-1]_ii (K includes noise)."""
    Kinv = np.linalg.inv(K)
    return float(np.mean(np.abs((Kinv @ Y) / np.diag(Kinv)[:, None])))


def _merge(base: dict, extra: dict) -> dict:
    for key, value in extra.items():
        base[key] = (
            _merge(base.get(key, {}), value)
            if isinstance(value, dict) and isinstance(base.get(key), dict)
            else value
        )
    return base


def qgp_vs_rbf(cfg: dict, smart_meter) -> list:
    params = cfg["params"]["qgp_groups"]
    q, c = params["qgp"], params["classical_gp"]
    groups = experiments._customer_columns(
        smart_meter, cfg, params["groups"], data.QGP_GROUPS
    )
    rows = []
    for name, columns in groups.items():
        series = smart_meter.values[:, columns]
        for w, window in enumerate(data.forecast_windows(smart_meter, cfg["protocol"])):
            scaler = data.MinMaxScaler.fit(series[window.train])
            scaled = scaler.transform(series)
            train = scaled[window.train]
            X, Y = train[:-1], train[1:]
            Yc = Y - Y.mean(0)
            label = f"diag | group={name} | window={w}"
            predict_qgp, info = experiments._qgp_fit(params, int(cfg["seed"]))(
                X, Y, (name, w, 0), label
            )
            rdm, _ = qgp.pair_rdms(
                float(q["angle_scale"]) * X, q["pairs"], q["simulator"]
            )
            rdm = torch.as_tensor(rdm)
            Kq = gp.to_numpy(qgp.projected_kernel(rdm, rdm))
            Kq_noise = Kq + info["noise"] * np.eye(len(X))
            off = Kq[~np.eye(len(X), dtype=bool)]
            eig = np.clip(np.linalg.eigvalsh(Kq), 0, None)
            fitted = gp.fit_classical_gp(
                "rbf",
                torch.as_tensor(X),
                torch.as_tensor(Yc),
                int(c["iterations"]),
                float(c["lr"]),
                int(c["restarts"]),
                experiments._torch_gen(int(cfg["seed"]), "gp", "gp_rbf", name, w),
                label,
            )
            p = fitted["params"]
            Kr = gp.to_numpy(
                gp.classical_kernel("rbf", torch.as_tensor(X), torch.as_tensor(X), p)
            )
            noise_r = float(torch.exp(p["log_noise"]))
            Kr_noise = Kr + noise_r * np.eye(len(X))
            # in-sample one-step fit (posterior mean at the training inputs)
            fit_q = Kq @ np.linalg.solve(Kq_noise, Yc)
            fit_r = Kr @ np.linalg.solve(Kr_noise, Yc)
            # one-step out-of-sample at the first forecast hour
            pred_q, _ = predict_qgp(scaled[window.origin])
            pred_r_mean, _ = gp.predict_classical_gp(
                "rbf",
                fitted,
                torch.as_tensor(X),
                torch.as_tensor(Yc),
                torch.as_tensor(scaled[window.origin][None, :]),
            )
            pred_r = gp.to_numpy(pred_r_mean)[0] + Y.mean(0)
            truth = scaled[window.origin + 1]
            rows.append(
                {
                    "group": name,
                    "window": w,
                    "target_var_scaled": float(Yc.var()),
                    "qgp_noise": info["noise"],
                    "qgp_kernel_offdiag_mean": float(off.mean()),
                    "qgp_kernel_offdiag_min": float(off.min()),
                    "qgp_kernel_participation_ratio": float(
                        eig.sum() ** 2 / (eig**2).sum()
                    ),
                    "rbf_lengthscale": float(torch.exp(p["log_lengthscale"])),
                    "rbf_amplitude": float(torch.exp(p["log_amplitude"])),
                    "rbf_noise": noise_r,
                    "rbf_kernel_participation_ratio": float(
                        np.clip(np.linalg.eigvalsh(Kr), 0, None).sum() ** 2
                        / (np.clip(np.linalg.eigvalsh(Kr), 0, None) ** 2).sum()
                    ),
                    "insample_mae_scaled": {
                        "qgp": float(np.abs(fit_q - Yc).mean()),
                        "gp_rbf": float(np.abs(fit_r - Yc).mean()),
                        "train_mean": float(np.abs(Yc).mean()),
                    },
                    "loo_mae_scaled": {
                        "qgp": _loo_mae(Kq_noise, Yc),
                        "gp_rbf": _loo_mae(Kr_noise, Yc),
                    },
                    "first_hour_mae_scaled": {
                        "qgp": float(np.abs(pred_q - truth).mean()),
                        "gp_rbf": float(np.abs(pred_r - truth).mean()),
                        "persistence": float(
                            np.abs(scaled[window.origin] - truth).mean()
                        ),
                    },
                }
            )
            logger.info("DIAG_QGP_COMPLETED | group=%s | window=%d", name, w)
    return rows


def data_difficulty(cfg: dict, smart_meter) -> dict:
    windows = data.forecast_windows(smart_meter, cfg["protocol"])
    out = {}
    for table_name, table in (
        ("kqrc_triplet", data.KQRC_TRIPLETS),
        ("qgp_group", data.QGP_GROUPS),
    ):
        cols = experiments._customer_columns(smart_meter, cfg, list(table), table)
        for name, columns in cols.items():
            series = smart_meter.values[:, columns]
            mae, rel, cv, level = [], [], [], []
            for window in windows:
                target = series[window.test]
                last = series[window.origin]
                mae.append(np.abs(target - last).mean())
                rel.append(np.abs(target - last).mean() / np.abs(target).mean())
                cv.append(
                    float(np.mean(target.std(0) / np.maximum(target.mean(0), 1e-9)))
                )
                level.append(target.mean())
            out[f"{table_name} {name}"] = {
                "persistence_mae_kwh": float(np.mean(mae)),
                "persistence_relative_error": float(np.mean(rel)),
                "forecast_hours_cv": float(np.mean(cv)),
                "forecast_hours_mean_kwh": float(np.mean(level)),
            }
    return out


def kqrc_level(cfg: dict, smart_meter, e3_run: Path) -> dict:
    records = json.loads((e3_run / "records.json").read_text(encoding="utf-8"))
    index = data.paper_index_map(smart_meter, cfg["dataset"])
    windows = data.forecast_windows(smart_meter, cfg["protocol"])
    refs = {"train_mean": [], "last_3h_mean": [], "last_value": []}
    by_model = {}
    for r in records:
        if r["model"] not in ("kqrc_rm", "esn_krr", "persistence"):
            continue
        window = windows[r["window"]]
        x = smart_meter.values[:, index[r["customer_index"]]]
        level = float(np.mean(r["prediction_kwh"]))
        target = np.array(r["target_kwh"])
        candidates = {
            "train_mean": x[window.train].mean(),
            "last_3h_mean": x[window.origin - 2 : window.origin + 1].mean(),
            "last_value": x[window.origin],
        }
        entry = by_model.setdefault(r["model"], {k: [] for k in refs})
        for k, v in candidates.items():
            entry[k].append(abs(level - v))
        if r["model"] == "persistence":
            for k, v in candidates.items():
                refs[k].append(float(np.abs(target - v).mean()))
    return {
        "mean_abs_gap_between_forecast_level_and_reference_kwh": {
            m: {k: float(np.mean(v)) for k, v in e.items()} for m, e in by_model.items()
        },
        "mae_of_constant_reference_forecasts_kwh": {
            k: float(np.mean(v)) for k, v in refs.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e3-run", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
    )
    cfg = load_config(PAPER_DIR / "configs" / "defaults.json")
    cfg = _merge(
        cfg,
        json.loads((PAPER_DIR / "configs" / "e5_qgp_groups_original.json").read_text()),
    )
    cfg["data_root"] = str((PAPER_DIR / cfg["data_root"]).resolve())
    torch.manual_seed(0)
    smart_meter = data.load_smart_meter(cfg)
    result = {
        "note": "diagnostic only; substitute-data; protocol and fits as in the E5 / E3 evidence runs",
        "qgp_vs_rbf_one_step": qgp_vs_rbf(cfg, smart_meter),
        "data_difficulty": data_difficulty(cfg, smart_meter),
        "kqrc_forecast_level": kqrc_level(cfg, smart_meter, Path(args.e3_run)),
    }
    rows = result["qgp_vs_rbf_one_step"]
    result["qgp_vs_rbf_summary"] = {
        key: {m: float(np.mean([r[key][m] for r in rows])) for m in rows[0][key]}
        for key in ("insample_mae_scaled", "loo_mae_scaled", "first_hour_mae_scaled")
    } | {
        k: float(np.mean([r[k] for r in rows]))
        for k in (
            "target_var_scaled",
            "qgp_noise",
            "qgp_kernel_offdiag_mean",
            "qgp_kernel_offdiag_min",
            "qgp_kernel_participation_ratio",
            "rbf_lengthscale",
            "rbf_amplitude",
            "rbf_noise",
            "rbf_kernel_participation_ratio",
        )
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    logger.info("DIAGNOSTICS_WRITTEN | path=%s", out.as_posix())


if __name__ == "__main__":
    main()
