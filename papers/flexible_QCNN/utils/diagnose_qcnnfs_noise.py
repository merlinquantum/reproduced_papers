"""Split the QCNNFS accuracy loss into conv-QAE, pool-QAE and readout-shot parts.

Usage (from the paper folder, with ``DATA_DIR`` pointing at the shared data root)::

    python utils/diagnose_qcnnfs_noise.py outdir/<table3_original sweep> --seed 0

For every (pair, stride) candidate of the given seed in a completed
``table3_stride_accuracy`` (variant ``original``) sweep, the linear CPNN is
retrained at the learning rate that run selected. Training is deterministic
per seed, so the retrained model must reproduce the run's recorded exact
accuracy; the script stops if it does not. On the full test pair it then
measures:

* accuracy with QAE noise on the conv layer only, on the pooling layer only,
  and on both, for several ``t``;
* accuracy with readout shots only (exact amplitudes);
* the FC readout margin ``|Prob(0,0) - Prob(1,0)|`` of Eq. (32), and the
  error amplification of each layer.

Writes ``noise_diagnosis.json`` next to the sweep's ``summary.json`` and to
``results/``.
"""

from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = PAPER_DIR.parents[1]
for import_root in (REPO_ROOT, PAPER_DIR):
    sys.path.insert(0, str(import_root))

import torch  # noqa: E402
from lib.data import load_split  # noqa: E402
from lib.models import ConvPoolNet, evaluate, train_with_lr_selection  # noqa: E402
from lib.qcnnfs import (  # noqa: E402
    QCNNFSGeometry,
    conv_features,
    conv_good_probability,
    fc_amplitude_weights,
    fc_probabilities,
    pool_good_probability,
    sample_qae,
    window_sums,
)

from runtime_lib.dtypes import resolve_config_dtypes  # noqa: E402

QAE_BITS = (4, 6, 8, 10, 12)
# Images per QAE sampling chunk: the outcome distribution holds 2^t values per feature.
CHUNK = 128
SHOTS = (100, 1000, 10000, 100000)


def _pipeline(images, kernel, fc_weight, geometry, conv_bits, pool_bits, generator):
    """``_pipeline_chunk`` over image chunks, concatenated."""
    parts = [
        _pipeline_chunk(
            images[i : i + CHUNK],
            kernel,
            fc_weight,
            geometry,
            conv_bits,
            pool_bits,
            generator,
        )
        for i in range(0, images.shape[0], CHUNK)
    ]
    return tuple(torch.cat(tensors) for tensors in zip(*parts))


def _pipeline_chunk(
    images, kernel, fc_weight, geometry, conv_bits, pool_bits, generator
):
    """Pooled features and exact FC distribution with per-layer QAE noise."""
    n, pool, side = geometry.kernel_size, geometry.pool_size, geometry.conv_side
    conv = conv_features(images, kernel, geometry.conv_stride)
    conv_amp = sample_qae(conv_good_probability(conv, n), conv_bits, generator)
    conv_est = (2 * n**2 * conv_amp - n**2).clamp(-1.0, 1.0)
    sums = window_sums(conv_est, pool, geometry.pool_stride)
    pool_amp = sample_qae(pool_good_probability(sums, pool, side), pool_bits, generator)
    pooled = ((2 * side**2 * pool**2 * pool_amp - pool**2) / pool**2).clamp(-1.0, 1.0)
    weights = fc_amplitude_weights(fc_weight).to(images.dtype)
    return (
        conv,
        conv_est,
        pooled.flatten(1),
        fc_probabilities(pooled.flatten(1), weights),
    )


def _accuracy(probabilities, targets, shots, generator):
    good = probabilities[..., 0]
    if shots is None:
        predictions = good.argmax(1)
    else:
        flat = probabilities.reshape(probabilities.shape[0], -1)
        counts = torch.multinomial(flat, shots, replacement=True, generator=generator)
        tallies = torch.stack(
            [torch.bincount(row, minlength=flat.shape[1]) for row in counts]
        )
        good_counts = tallies.reshape(probabilities.shape)[..., 0].to(torch.float64)
        # Random tie-breaking, as in qcnnfs_forward.
        good_counts = good_counts + 1e-6 * torch.rand(
            good_counts.shape, generator=generator
        )
        predictions = good_counts.argmax(1)
    return (predictions == targets).double().mean().item()


def diagnose_candidate(cfg: dict, run_dir: Path) -> dict:
    """Retrain one linear-CPNN candidate and decompose its QCNNFS noise."""
    metrics = json.loads((run_dir / "metrics.json").read_text())
    candidate = metrics["candidate"]
    pair, seed, stride = candidate["pair"], candidate["seed"], candidate["stride"]
    data_cfg = dict(cfg)
    data_cfg["dataset"] = {**cfg["dataset"], "classes": pair}
    train = load_split(data_cfg, "train", seed)
    val = load_split(data_cfg, "val", seed)
    images, targets = load_split(data_cfg, "test", seed)
    side, n, pool = (
        cfg["dataset"]["image_size"],
        cfg["model"]["kernel_size"],
        cfg["model"]["pool_size"],
    )

    def build():
        return ConvPoolNet(
            side, n, stride[0], pool, stride[1], 2, "none", False
        ).double()

    best, _ = train_with_lr_selection(
        build,
        train,
        val,
        [metrics["selected_lr"]],
        cfg["training"]["epochs"],
        cfg["training"]["batch_size"],
        seed,
        "diagnosis",
    )
    recorded = next(
        r["accuracy"]
        for r in metrics["records"]
        if r["model"] == "linear_cpnn" and r["split"] == "test"
    )
    retrained = evaluate(best.model, images, targets)[1]
    if abs(retrained - recorded) > 1e-12:
        raise RuntimeError(
            f"{run_dir.name}: retrained accuracy {retrained} != recorded {recorded}"
        )

    kernel = best.model.conv.weight.detach()[0, 0]
    fc_weight = best.model.fc.weight.detach()
    geometry = QCNNFSGeometry(side, n, stride[0], pool, stride[1], 2)
    generator = torch.Generator().manual_seed(zlib.crc32(run_dir.name.encode()))

    conv, _, pooled, exact_probs = _pipeline(
        images, kernel, fc_weight, geometry, None, None, generator
    )
    margin = (exact_probs[:, 0, 0] - exact_probs[:, 1, 0]).abs()
    result = {
        "run_id": run_dir.name,
        "pair": f"{pair[0]}-{pair[1]}",
        "stride": f"{stride[0]}-{stride[1]}",
        "seed": seed,
        "exact_accuracy": retrained,
        "conv_side": geometry.conv_side,
        "num_fc_inputs": geometry.num_fc_inputs,
        "conv_error_amplification": 2 * n**2,
        "pool_error_amplification": 2 * geometry.conv_side**2 * pool**2,
        "abs_conv_feature_median": conv.abs().median().item(),
        "abs_pooled_feature_median": pooled.abs().median().item(),
        "fc_margin_quantiles": {
            q: torch.quantile(margin, q).item() for q in (0.1, 0.25, 0.5, 0.75)
        },
        "qae": [],
        "shots": [],
    }
    for bits in QAE_BITS:
        row = {"t": bits}
        for label, conv_bits, pool_bits in (
            ("conv_only", bits, None),
            ("pool_only", None, bits),
            ("both", bits, bits),
        ):
            _, conv_est, pooled_est, probs = _pipeline(
                images, kernel, fc_weight, geometry, conv_bits, pool_bits, generator
            )
            row[f"accuracy_{label}"] = _accuracy(probs, targets, None, generator)
            row[f"pooled_rmse_{label}"] = (
                (pooled_est - pooled).pow(2).mean().sqrt().item()
            )
        result["qae"].append(row)
    for shots in SHOTS:
        result["shots"].append(
            {
                "shots": shots,
                "accuracy": _accuracy(exact_probs, targets, shots, generator),
            }
        )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sweep_dir", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    cfg = json.loads((args.sweep_dir / "config_snapshot.json").read_text())
    if cfg["experiment"] != "table3_stride_accuracy" or cfg["variant"] != "original":
        raise ValueError("Expected a table3_stride_accuracy original sweep")
    cfg = resolve_config_dtypes(cfg)
    run_dirs = sorted(
        d
        for d in (args.sweep_dir / "candidates").iterdir()
        if f"_seed{args.seed}_" in d.name
    )
    results = [diagnose_candidate(cfg, d) for d in run_dirs]
    payload = {"sweep": args.sweep_dir.name, "seed": args.seed, "candidates": results}
    for target in (
        args.sweep_dir / "noise_diagnosis.json",
        PAPER_DIR / "results" / "noise_diagnosis.json",
    ):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, indent=2))
    for r in results:
        print(
            f"{r['pair']} s={r['stride']} exact={r['exact_accuracy']:.4f} "
            f"|pooled| med={r['abs_pooled_feature_median']:.3f} "
            f"margin q50={r['fc_margin_quantiles'][0.5]:.4f} q10={r['fc_margin_quantiles'][0.1]:.5f} "
            f"amp conv={r['conv_error_amplification']} pool={r['pool_error_amplification']}"
        )
        for q in r["qae"]:
            print(
                f"   t={q['t']:2d} conv-only {q['accuracy_conv_only']:.3f} "
                f"pool-only {q['accuracy_pool_only']:.3f} both {q['accuracy_both']:.3f} "
                f"pooled rmse both {q['pooled_rmse_both']:.4f}"
            )
        print(
            "   shots:",
            ", ".join(f"{s['shots']}: {s['accuracy']:.3f}" for s in r["shots"]),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
