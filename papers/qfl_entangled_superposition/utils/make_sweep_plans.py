"""Generate the Phase 3 sweep plans under ``configs/sweeps/``.

Plans are generated, not hand-edited, so the exact candidate sets and the
selection rules are reproducible and declared before any sweep is launched.

Usage::

    python utils/make_sweep_plans.py ambiguity
    python utils/make_sweep_plans.py main --lambda-on distillation --aggregation-rule all_depths_nonempty
    python utils/make_sweep_plans.py regularizer --lambda-on ... --aggregation-rule ...
    python utils/make_sweep_plans.py power --lambda-on ... --aggregation-rule ...
    python utils/make_sweep_plans.py classical_lr_calibration --lambda-on ... --aggregation-rule ...
    python utils/make_sweep_plans.py classical_main --lambda-on ... --aggregation-rule ... --classical-lr <P5-T lr>
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

SEEDS = [0, 1, 2, 3, 4]
WORKERS = 5
ALPHAS = [0.1, 1.0, 10.0]
SNRS = [11.0, 13.0, 15.0, 17.0, 19.0]
OUT = Path(__file__).resolve().parents[1] / "configs" / "sweeps"
SELECTION_METRIC = "final_validation.accuracy[-1]"


def tag(value: float) -> str:
    return f"{value:g}"


def candidate(name: str, **overrides) -> dict:
    return {"name": name, "overrides": overrides}


def write(plan: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{plan['sweep_id']}.json"
    expected = len(plan["candidates"]) * len(plan["seeds"])
    plan["expected_runs"] = expected
    path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(
        f"{path.name}: {len(plan['candidates'])} candidates x {len(plan['seeds'])} seeds = {expected} runs"
    )


def fixed(args) -> dict:
    base = {
        "training": {"lambda_on": args.lambda_on},
        "federated": {"aggregation_rule": args.aggregation_rule},
    }
    if args.init_normal_scale is not None:
        # Near-identity initialisation N(0, scale^2) for every candidate
        # (eSQFL and baselines alike), chosen after the F1 fidelity sweep.
        base["model"] = {"init": "normal", "init_scale": args.init_normal_scale}
    return base


def merge(base: dict, extra: dict) -> dict:
    out = {k: dict(v) if isinstance(v, dict) else v for k, v in base.items()}
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = value
    return out


def ambiguity() -> None:
    names = []
    cands = []
    for lam in ("cross_entropy", "distillation"):
        for rule in ("all_depths_nonempty", "per_depth"):
            name = f"lambda_on_{lam}__{rule}"
            names.append(name)
            cands.append(
                candidate(
                    name,
                    training={"lambda_on": lam},
                    federated={"aggregation_rule": rule},
                )
            )
    write(
        {
            "sweep_id": "ambiguity_lambda_aggregation",
            "purpose": "Resolve two paper contradictions by a controlled comparison: lambda on CE (Eq. 12) vs on IPFD (Sec. VI-B text), and aggregation rule (Alg. 2 prose vs per-depth). alpha=0.1, 17 dB, u'=2.0, L=3, defaults otherwise.",
            "seeds": SEEDS,
            "workers": WORKERS,
            "selection": {
                "metric": SELECTION_METRIC,
                "direction": "maximize",
                "tie_tolerance": 0.01,
                "groups": {"lambda_on_x_aggregation": names},
                "tie_handling": "Report all tied candidates. A tie within tolerance does not select; keep the literal paper reading (lambda_on cross_entropy, aggregation all_depths_nonempty) only if it is among the tied candidates, otherwise choose the tied candidate with fewest deviations and log it.",
            },
            "comparisons": [
                {
                    "name": "lambda_on_distillation_vs_cross_entropy (prose aggregation)",
                    "a": "lambda_on_distillation__all_depths_nonempty",
                    "b": "lambda_on_cross_entropy__all_depths_nonempty",
                    "metric": "final_test.accuracy[-1]",
                },
                {
                    "name": "per_depth_vs_prose_aggregation (lambda on distillation)",
                    "a": "lambda_on_distillation__per_depth",
                    "b": "lambda_on_distillation__all_depths_nonempty",
                    "metric": "final_test.accuracy[-1]",
                },
            ],
            "candidates": cands,
        }
    )


def main_comparison(args) -> None:
    base = fixed(args)
    cands, comparisons = [], []
    for alpha in ALPHAS:
        for snr in SNRS:
            cands.append(
                candidate(
                    f"esqfl_snr{tag(snr)}_a{tag(alpha)}",
                    **merge(
                        base,
                        {
                            "dataset": {"dirichlet_alpha": alpha},
                            "federated": {"channel": {"avg_snr_db": snr}},
                        },
                    ),
                )
            )
        a = tag(alpha)
        cands.append(
            candidate(
                f"vanilla_qfl_snr17_a{a}",
                **merge(
                    base,
                    {
                        "dataset": {"dirichlet_alpha": alpha},
                        "model": {"architecture": "rotation_cnot"},
                        "training": {
                            "distillation": "none",
                            "loss_depths": "full_only",
                        },
                        "federated": {
                            "scheme": "single_message",
                            "channel": {"avg_snr_db": 17.0},
                        },
                    },
                ),
            )
        )
        cands.append(
            candidate(
                f"vanilla_sqnn_snr17_a{a}",
                **merge(
                    base,
                    {
                        "dataset": {"dirichlet_alpha": alpha},
                        "model": {"architecture": "rotation_cnot"},
                        "federated": {"channel": {"avg_snr_db": 17.0}},
                    },
                ),
            )
        )
        cands.append(
            candidate(
                f"esqfl_ideal_channel_a{a}",
                **merge(
                    base,
                    {
                        "dataset": {"dirichlet_alpha": alpha},
                        "federated": {"scheme": "ideal"},
                    },
                ),
            )
        )
        for metric_name, idx in (("L3", -1), ("L1", 0)):
            comparisons.append(
                {
                    "name": f"esqfl_vs_vanilla_qfl_a{a}_{metric_name}",
                    "a": f"esqfl_snr17_a{a}",
                    "b": f"vanilla_qfl_snr17_a{a}",
                    "metric": f"final_test.accuracy[{idx}]",
                }
            )
        comparisons.append(
            {
                "name": f"esqfl_vs_vanilla_sqnn_a{a}_L3",
                "a": f"esqfl_snr17_a{a}",
                "b": f"vanilla_sqnn_snr17_a{a}",
                "metric": "final_test.accuracy[-1]",
            }
        )
        comparisons.append(
            {
                "name": f"esqfl_vs_vanilla_sqnn_a{a}_entropy_L2",
                "a": f"esqfl_snr17_a{a}",
                "b": f"vanilla_sqnn_snr17_a{a}",
                "metric": "final_test.entanglement_entropy[1]",
            }
        )
        comparisons.append(
            {
                "name": f"esqfl_vs_ideal_channel_a{a}_L3",
                "a": f"esqfl_snr17_a{a}",
                "b": f"esqfl_ideal_channel_a{a}",
                "metric": "final_test.accuracy[-1]",
            }
        )
        comparisons.append(
            {
                "name": f"esqfl_snr19_vs_snr11_a{a}_L3",
                "a": f"esqfl_snr19_a{a}",
                "b": f"esqfl_snr11_a{a}",
                "metric": "final_test.accuracy[-1]",
            }
        )
    for u_prime in (1.0, 3.0):
        for scheme_name, extra in (
            ("esqfl", {}),
            (
                "vanilla_qfl",
                {
                    "model": {"architecture": "rotation_cnot"},
                    "training": {"distillation": "none", "loss_depths": "full_only"},
                    "federated": {"scheme": "single_message"},
                },
            ),
        ):
            overrides = merge(
                merge(
                    base,
                    {
                        "dataset": {"dirichlet_alpha": 10.0},
                        "federated": {
                            "channel": {
                                "avg_snr_db": 17.0,
                                "rate_threshold_sinr": u_prime,
                            }
                        },
                    },
                ),
                extra,
            )
            cands.append(
                candidate(f"{scheme_name}_uprime{tag(u_prime)}_snr17_a10", **overrides)
            )
        comparisons.append(
            {
                "name": f"esqfl_vs_vanilla_qfl_uprime{tag(u_prime)}_a10_L3",
                "a": f"esqfl_uprime{tag(u_prime)}_snr17_a10",
                "b": f"vanilla_qfl_uprime{tag(u_prime)}_snr17_a10",
                "metric": "final_test.accuracy[-1]",
            }
        )
    sweep_id = "main_comparison"
    purpose = "E1/E2/E3 and sensitivity: eSQFL accuracy vs average SNR and Dirichlet alpha (Fig. 4), eSQFL vs Vanilla QFL (Fig. 5), CU gates vs Vanilla SQNN (Fig. 6), ideal-channel control, and u' sensitivity. Fixed: u'=2.0 (except the sensitivity candidates), L=3, 100 rounds, E=10, lambda=0.01."
    if args.init_normal_scale is not None:
        sweep_id += f"_init_normal{tag(args.init_normal_scale)}"
        purpose += f" Every candidate starts from N(0, {tag(args.init_normal_scale)}^2) (near-identity init, chosen by the user after sweep F1); lr is the paper's 0.01."
    write(
        {
            "sweep_id": sweep_id,
            "purpose": purpose,
            "seeds": SEEDS,
            "workers": WORKERS,
            "selection": None,
            "comparisons": comparisons,
            "candidates": cands,
        }
    )


def regularizer(args) -> None:
    base = fixed(args)
    cands, groups, comparisons = [], {}, []
    for alpha in (0.1, 10.0):
        a = tag(alpha)
        names = []
        for lam in (0.0, 0.001, 0.01, 1.0):
            name = f"ipfd_lambda{tag(lam)}_a{a}"
            names.append(name)
            cands.append(
                candidate(
                    name,
                    **merge(
                        base,
                        {
                            "dataset": {"dirichlet_alpha": alpha},
                            "training": {
                                "balance_lambda": lam,
                                "distillation": "fidelity",
                            },
                        },
                    ),
                )
            )
        groups[f"lambda_alpha{a}"] = names
        cands.append(
            candidate(
                f"ipkd_lambda0.01_a{a}",
                **merge(
                    base,
                    {
                        "dataset": {"dirichlet_alpha": alpha},
                        "training": {"balance_lambda": 0.01, "distillation": "kl"},
                    },
                ),
            )
        )
        for depth, idx in (("L1", 0), ("L2", 1), ("L3", 2)):
            comparisons.append(
                {
                    "name": f"ipfd_vs_ipkd_a{a}_accuracy_{depth}",
                    "a": f"ipfd_lambda0.01_a{a}",
                    "b": f"ipkd_lambda0.01_a{a}",
                    "metric": f"final_test.accuracy[{idx}]",
                }
            )
        comparisons.append(
            {
                "name": f"ipfd_vs_ipkd_a{a}_fidelity_L1",
                "a": f"ipfd_lambda0.01_a{a}",
                "b": f"ipkd_lambda0.01_a{a}",
                "metric": "final_test.fidelity_to_full[0]",
            }
        )
        comparisons.append(
            {
                "name": f"ipfd_lambda0.01_vs_lambda0_a{a}_L3",
                "a": f"ipfd_lambda0.01_a{a}",
                "b": f"ipfd_lambda0_a{a}",
                "metric": "final_test.accuracy[-1]",
            }
        )
    write(
        {
            "sweep_id": "regularizer_lambda",
            "purpose": "E4/E6: lambda grid {0, 0.001, 0.01, 1} for IPFD at alpha 0.1 and 10 (Fig. 8) and IPFD vs IPKD (Fig. 7). 17 dB, u'=2.0, L=3. lambda semantics and aggregation rule fixed by the ambiguity sweep.",
            "seeds": SEEDS,
            "workers": WORKERS,
            "selection": {
                "metric": SELECTION_METRIC,
                "direction": "maximize",
                "tie_tolerance": 0.01,
                "groups": groups,
                "tie_handling": "Report all tied candidates; no winner is declared within tolerance.",
            },
            "comparisons": comparisons,
            "candidates": cands,
        }
    )


def power(args) -> None:
    base = merge(
        fixed(args),
        {
            "dataset": {"dirichlet_alpha": 10.0},
            "federated": {"channel": {"avg_snr_db": 17.0, "rate_threshold_sinr": 2.0}},
        },
    )
    rng = np.random.default_rng(123)
    u_prime = 2.0

    def feasible(nu: np.ndarray) -> bool:
        tail = np.concatenate([np.cumsum(nu[::-1])[::-1][1:], [0.0]])
        return bool(np.all(nu / u_prime - tail > 1e-3))

    randoms = []
    while len(randoms) < 5:
        draw = np.sort(rng.dirichlet(np.ones(3)))[::-1]
        if feasible(draw):
            randoms.append([round(float(v), 4) for v in draw / draw.sum()])
    cands = [candidate("L3_nu_optimal", **merge(base, {}))]
    cands.append(
        candidate(
            "L3_nu_paper_optimal",
            **merge(
                base, {"federated": {"power_allocation": [0.8909, 0.0989, 0.0102]}}
            ),
        )
    )
    cands.append(
        candidate(
            "L3_nu_paper_comparison",
            **merge(base, {"federated": {"power_allocation": [0.917, 0.082, 0.001]}}),
        )
    )
    for i, draw in enumerate(randoms, start=1):
        cands.append(
            candidate(
                f"L3_nu_random{i}",
                **merge(base, {"federated": {"power_allocation": draw}}),
            )
        )
    # Table II L=2 values; the paper's nu* sums to 1.0028, so it is renormalised.
    star = np.array([0.8969, 0.1059])
    star = (star / star.sum()).round(4).tolist()
    cands.append(
        candidate("L2_nu_optimal", **merge(base, {"model": {"num_layers": 2}}))
    )
    cands.append(
        candidate(
            "L2_nu_paper_optimal_renormalised",
            **merge(
                base,
                {"model": {"num_layers": 2}, "federated": {"power_allocation": star}},
            ),
        )
    )
    cands.append(
        candidate(
            "L2_nu_paper_comparison",
            **merge(
                base,
                {
                    "model": {"num_layers": 2},
                    "federated": {"power_allocation": [0.8333, 0.1667]},
                },
            ),
        )
    )
    comparisons = [
        {
            "name": "L3_optimal_vs_paper_comparison",
            "a": "L3_nu_optimal",
            "b": "L3_nu_paper_comparison",
            "metric": "final_test.accuracy[-1]",
        },
        {
            "name": "L3_paper_optimal_vs_paper_comparison",
            "a": "L3_nu_paper_optimal",
            "b": "L3_nu_paper_comparison",
            "metric": "final_test.accuracy[-1]",
        },
        {
            "name": "L2_optimal_vs_paper_comparison",
            "a": "L2_nu_optimal",
            "b": "L2_nu_paper_comparison",
            "metric": "final_test.accuracy[-1]",
        },
        {
            "name": "L2_paper_optimal_vs_paper_comparison",
            "a": "L2_nu_paper_optimal_renormalised",
            "b": "L2_nu_paper_comparison",
            "metric": "final_test.accuracy[-1]",
        },
    ] + [
        {
            "name": f"L3_optimal_vs_random{i}",
            "a": "L3_nu_optimal",
            "b": f"L3_nu_random{i}",
            "metric": "final_test.accuracy[-1]",
        }
        for i in range(1, 6)
    ]
    write(
        {
            "sweep_id": "power_allocation",
            "purpose": "E5 (Table II): optimal SC power allocation vs the paper's comparison allocation, the paper's own nu*, and 5 random feasible allocations (seeded draws, fixed here), for L=3 and L=2. alpha=10, 17 dB, u'=2.0 (Table II conditions are not stated).",
            "seeds": SEEDS,
            "workers": WORKERS,
            "selection": None,
            "random_allocations_L3": randoms,
            "comparisons": comparisons,
            "candidates": cands,
        }
    )


def encoder_readout(args) -> None:
    """Probe the paper-unspecified encoder mapping, readout and observable scale.

    All candidates start near the identity, N(0, 0.1^2), the setting that
    reproduces the paper's inter-depth fidelity (sweep F1).
    """
    base = merge(
        fixed(args),
        {
            "dataset": {"dirichlet_alpha": 10.0},
            "model": {"init": "normal", "init_scale": 0.1},
            "federated": {"channel": {"avg_snr_db": 17.0}},
        },
    )
    cands, names, comparisons = [], [], []
    for mapping in ("rows", "quadrants"):
        for readout, short in (("z_per_qubit", "z"), ("two_qubit_projectors", "proj")):
            for scale in (2.0, 5.0, 10.0):
                for lr in (0.01, 0.05):
                    name = f"{mapping}_{short}_a{tag(scale)}_lr{tag(lr)}"
                    names.append(name)
                    cands.append(
                        candidate(
                            name,
                            **merge(
                                base,
                                {
                                    "model": {
                                        "pixel_mapping": mapping,
                                        "readout": readout,
                                        "observable_scale": scale,
                                    },
                                    "training": {"lr": lr},
                                },
                            ),
                        )
                    )
    reference = "rows_z_a2_lr0.01"
    for name in names:
        if name == reference:
            continue
        for metric in ("final_test.accuracy[-1]", "final_test.fidelity_to_full[0]"):
            comparisons.append(
                {
                    "name": f"{name}_vs_reference_{metric.split('.')[1].split('[')[0]}",
                    "a": name,
                    "b": reference,
                    "metric": metric,
                }
            )
    write(
        {
            "sweep_id": "encoder_readout_scale",
            "purpose": "Test whether the paper-unspecified encoder mapping (rows vs 2x2 quadrants), readout (Z per qubit vs 2-qubit projectors) and observable scale a {2, 5, 10} explain the fidelity-accuracy trade-off, at lr {0.01, 0.05}. Near-identity init N(0, 0.1^2), alpha 10, 17 dB, u'=2, IPFD lambda 0.01 teacher detached. Reference = rows_z_a2_lr0.01 (S2c setting).",
            "seeds": SEEDS,
            "workers": WORKERS,
            "selection": {
                "metric": SELECTION_METRIC,
                "direction": "maximize",
                "tie_tolerance": 0.01,
                "groups": {"all": names},
                "constraint": "Constrained selection (utils/select_constrained.py --min-fidelity 0.90 0.95): among candidates whose mean final_validation.fidelity_to_full[0] >= 0.90 and [1] >= 0.95, maximise mean final_validation.accuracy[-1]; ties within 0.01 -> report all, prefer rows/z/a2 (fewest new assumptions), then smaller lr. Test metrics are not used for selection.",
                "tie_handling": "Unconstrained group ranking is reported for reference only.",
            },
            "comparisons": comparisons,
            "candidates": cands,
        }
    )


def merlin(args) -> None:
    """Phase 4 MerLin adaptation: reduced main comparison mirroring sweep S2c.

    Candidate names equal the S2c names so that results pair by candidate and
    seed with the gate-model sweep `main_comparison_init_normal0.1`.
    """
    photonic = {"backend": "merlin", "init": "normal", "init_scale": 0.1}
    base = merge(fixed(args), {"model": photonic})
    vanilla_qfl = {
        "model": {"architecture": "phase_fixed_mixing"},
        "training": {"distillation": "none", "loss_depths": "full_only"},
        "federated": {"scheme": "single_message"},
    }
    esqfl = {"model": {"architecture": "mzi_mesh"}}
    vanilla_sqnn = {"model": {"architecture": "phase_fixed_mixing"}}
    cands, comparisons = [], []
    for alpha in ALPHAS:
        a = tag(alpha)
        for name, extra in (
            (f"esqfl_snr17_a{a}", esqfl),
            (f"vanilla_qfl_snr17_a{a}", vanilla_qfl),
            (f"vanilla_sqnn_snr17_a{a}", vanilla_sqnn),
        ):
            overrides = merge(
                merge(
                    base,
                    {
                        "dataset": {"dirichlet_alpha": alpha},
                        "federated": {"channel": {"avg_snr_db": 17.0}},
                    },
                ),
                extra,
            )
            cands.append(candidate(name, **overrides))
        for metric_name, idx in (("L3", -1), ("L1", 0)):
            comparisons.append(
                {
                    "name": f"esqfl_vs_vanilla_qfl_a{a}_{metric_name}",
                    "a": f"esqfl_snr17_a{a}",
                    "b": f"vanilla_qfl_snr17_a{a}",
                    "metric": f"final_test.accuracy[{idx}]",
                }
            )
        comparisons.append(
            {
                "name": f"esqfl_vs_vanilla_sqnn_a{a}_L3",
                "a": f"esqfl_snr17_a{a}",
                "b": f"vanilla_sqnn_snr17_a{a}",
                "metric": "final_test.accuracy[-1]",
            }
        )
        comparisons.append(
            {
                "name": f"esqfl_vs_vanilla_sqnn_a{a}_entropy_L2",
                "a": f"esqfl_snr17_a{a}",
                "b": f"vanilla_sqnn_snr17_a{a}",
                "metric": "final_test.entanglement_entropy[1]",
            }
        )
    alpha_10 = {"dataset": {"dirichlet_alpha": 10.0}}
    for snr in (11.0, 19.0):
        cands.append(
            candidate(
                f"esqfl_snr{tag(snr)}_a10",
                **merge(
                    merge(base, alpha_10),
                    merge(esqfl, {"federated": {"channel": {"avg_snr_db": snr}}}),
                ),
            )
        )
    cands.append(
        candidate(
            "esqfl_ideal_channel_a10",
            **merge(
                merge(base, alpha_10), merge(esqfl, {"federated": {"scheme": "ideal"}})
            ),
        )
    )
    comparisons += [
        {
            "name": "esqfl_snr19_vs_snr11_a10_L3",
            "a": "esqfl_snr19_a10",
            "b": "esqfl_snr11_a10",
            "metric": "final_test.accuracy[-1]",
        },
        {
            "name": "esqfl_vs_ideal_channel_a10_L3",
            "a": "esqfl_snr17_a10",
            "b": "esqfl_ideal_channel_a10",
            "metric": "final_test.accuracy[-1]",
        },
    ]
    write(
        {
            "sweep_id": "merlin_main_comparison" + (args.sweep_suffix or ""),
            "purpose": "Phase 4 MerLin ADAPTATION (reduced-scope validation): 3 photons / 6 modes, Fock space, mzi_mesh (eSQNN counterpart) vs phase_fixed_mixing (Vanilla SQNN / Vanilla QFL counterpart); near-identity init N(0, 0.1^2), lr 0.01, lambda 0.01, u'=2. Paired by name and seed with gate-model sweep main_comparison_init_normal0.1 (S2c).",
            "seeds": SEEDS,
            "workers": WORKERS,
            "selection": None,
            "comparisons": comparisons,
            "candidates": cands,
        }
    )


MERLIN_TUNING_SCHEMES = {
    "esqfl": {"model": {"architecture": "mzi_mesh"}},
    "vanilla_qfl": {
        "model": {"architecture": "phase_fixed_mixing"},
        "training": {"distillation": "none", "loss_depths": "full_only"},
        "federated": {"scheme": "single_message"},
    },
    "vanilla_sqnn": {"model": {"architecture": "phase_fixed_mixing"}},
}
MERLIN_TUNING_ENCODINGS = {"pi": math.pi, "halfpi": math.pi / 2}


def merlin_tuning(args) -> None:
    """Validation-selected tuning of a, lr and encoding scale for all photonic models.

    Every scheme gets the same grid and the same selection rule, so the
    comparison between the selected configurations stays fair.
    """
    base = merge(
        fixed(args),
        {
            "dataset": {"dirichlet_alpha": 10.0},
            "model": {"backend": "merlin", "init": "normal", "init_scale": 0.1},
            "federated": {"channel": {"avg_snr_db": 17.0}},
        },
    )
    cands, groups = [], {}
    for scheme, extra in MERLIN_TUNING_SCHEMES.items():
        names = []
        for scale in (2.0, 5.0, 10.0):
            for lr in (0.01, 0.05):
                for enc_name, enc in MERLIN_TUNING_ENCODINGS.items():
                    name = f"{scheme}_a{tag(scale)}_lr{tag(lr)}_enc{enc_name}"
                    names.append(name)
                    overrides = merge(
                        merge(base, extra),
                        {
                            "model": {"observable_scale": scale, "encoding_scale": enc},
                            "training": {"lr": lr},
                        },
                    )
                    cands.append(candidate(name, **overrides))
        groups[scheme] = names
    write(
        {
            "sweep_id": "merlin_tuning",
            "purpose": "Validation-selected tuning of the MerLin adaptation: observable scale a {2, 5, 10} x lr {0.01, 0.05} x encoding scale {pi, pi/2}, the same grid for photonic eSQFL (mzi_mesh), Vanilla QFL and Vanilla SQNN (phase_fixed_mixing). alpha 10, 17 dB, init N(0, 0.1^2), lambda 0.01, u'=2. Reference per scheme: a2_lr0.01_encpi (= merlin_main_comparison_rerun setting).",
            "seeds": SEEDS,
            "workers": WORKERS,
            "selection": {
                "metric": SELECTION_METRIC,
                "direction": "maximize",
                "tie_tolerance": 0.01,
                "groups": groups,
                "tie_handling": "Within 0.01 of the best mean validation L3 accuracy, report all tied candidates and select the one closest to the reference (fewest changed knobs, order a, lr, encoding), then the smaller a, then the smaller lr. Test metrics are not used for selection.",
            },
            "comparisons": [],
            "candidates": cands,
        }
    )


CLASSICAL_MODEL = {
    "model": {
        "backend": "classical",
        "architecture": "ring_residual",
        "init": "normal",
        "init_scale": 0.1,
    },
    # IPFD needs a quantum state; the classical control uses in-place KL.
    "training": {"distillation": "kl"},
}
CLASSICAL_LR_GRID = (0.01, 0.02, 0.05, 0.1, 0.2)  # the D2 grid of the gate models


def classical_lr_calibration(args) -> None:
    """Phase 5 sweep P5-T: lr of the classical control, same grid and rule as D2."""
    base = merge(
        merge(fixed(args), CLASSICAL_MODEL),
        {
            "dataset": {"dirichlet_alpha": 10.0},
            "federated": {"channel": {"avg_snr_db": 17.0}},
        },
    )
    names = [f"classical_lr{tag(lr)}" for lr in CLASSICAL_LR_GRID]
    cands = [
        candidate(name, **merge(base, {"training": {"lr": lr}}))
        for name, lr in zip(names, CLASSICAL_LR_GRID, strict=True)
    ]
    write(
        {
            "sweep_id": "classical_lr_calibration",
            "purpose": "Phase 5 P5-T: learning rate of the classical 36-parameter control (ring_residual, KL in-place distillation, init N(0, 0.1^2)) on the D2 grid {0.01, 0.02, 0.05, 0.1, 0.2}, alpha 10, 17 dB, u'=2, lambda 0.01, 100 rounds. Same grid, budget and rule as the gate-model calibration D2.",
            "seeds": SEEDS,
            "workers": WORKERS,
            "selection": {
                "metric": SELECTION_METRIC,
                "direction": "maximize",
                "tie_tolerance": 0.01,
                "groups": {"classical": names},
                "tie_handling": "Ties: choose the smallest lr among tied candidates (closest to the paper's 0.01), as D2. Validation accuracy of the full-depth model; test metrics are not used.",
            },
            "comparisons": [],
            "candidates": cands,
        }
    )


def classical_main_comparison(args) -> None:
    """Phase 5 sweep P5-M: classical control at the P5-T selected lr."""
    if args.classical_lr is None:
        raise SystemExit("--classical-lr (the P5-T selected lr) is required")
    base = merge(
        merge(fixed(args), CLASSICAL_MODEL), {"training": {"lr": args.classical_lr}}
    )
    settings = [
        (f"classical_snr17_a{tag(alpha)}", alpha, {"channel": {"avg_snr_db": 17.0}})
        for alpha in ALPHAS
    ] + [
        ("classical_snr11_a0.1", 0.1, {"channel": {"avg_snr_db": 11.0}}),
        ("classical_snr19_a0.1", 0.1, {"channel": {"avg_snr_db": 19.0}}),
        ("classical_ideal_channel_a0.1", 0.1, {"scheme": "ideal"}),
    ]
    cands = [
        candidate(
            name,
            **merge(
                base, {"dataset": {"dirichlet_alpha": alpha}, "federated": federated}
            ),
        )
        for name, alpha, federated in settings
    ]
    write(
        {
            "sweep_id": "classical_main_comparison",
            "purpose": f"Phase 5 P5-M: classical 36-parameter control at the P5-T validation-selected lr {args.classical_lr:g}: alpha 0.1/1/10 at 17 dB, alpha 0.1 at 11 and 19 dB, alpha 0.1 ideal channel. Comparisons against the gate and MerLin sweeps are made by utils/compare_classical.py.",
            "seeds": SEEDS,
            "workers": WORKERS,
            "selection": None,
            "comparisons": [
                {
                    "name": "classical_snr19_vs_snr11_a0.1_L3",
                    "a": "classical_snr19_a0.1",
                    "b": "classical_snr11_a0.1",
                    "metric": "final_test.accuracy[-1]",
                },
                {
                    "name": "classical_vs_ideal_channel_a0.1_L3",
                    "a": "classical_snr17_a0.1",
                    "b": "classical_ideal_channel_a0.1",
                    "metric": "final_test.accuracy[-1]",
                },
            ],
            "candidates": cands,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "which",
        choices=[
            "ambiguity",
            "main",
            "regularizer",
            "power",
            "encoder_readout",
            "merlin",
            "merlin_tuning",
            "classical_lr_calibration",
            "classical_main",
        ],
    )
    parser.add_argument("--lambda-on", choices=["cross_entropy", "distillation"])
    parser.add_argument(
        "--aggregation-rule", choices=["all_depths_nonempty", "per_depth"]
    )
    parser.add_argument(
        "--init-normal-scale",
        type=float,
        help="Start every candidate from N(0, scale^2) instead of the default uniform init; appended to the sweep id.",
    )
    parser.add_argument(
        "--sweep-suffix",
        help="Suffix appended to the merlin sweep id (used for the verifiably pre-planned re-run).",
    )
    parser.add_argument(
        "--classical-lr",
        type=float,
        help="P5-T validation-selected lr for the classical_main plan.",
    )
    args = parser.parse_args()
    if args.which == "ambiguity":
        ambiguity()
        return
    if args.lambda_on is None or args.aggregation_rule is None:
        parser.error(
            "--lambda-on and --aggregation-rule are required (fixed by the ambiguity sweep)"
        )
    {
        "main": main_comparison,
        "regularizer": regularizer,
        "power": power,
        "encoder_readout": encoder_readout,
        "merlin": merlin,
        "merlin_tuning": merlin_tuning,
        "classical_lr_calibration": classical_lr_calibration,
        "classical_main": classical_main_comparison,
    }[args.which](args)


if __name__ == "__main__":
    main()
