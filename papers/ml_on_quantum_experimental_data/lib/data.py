"""Dataset construction for every experiment, behind one interface.

All hardware-derived data are the ``simulated_noise_model`` substitute
(LOG.md Synthetic Data Specification, evidence level V4). Each dataset is a
pure function of (generator config, seed): independent random streams come
from ``numpy.random.SeedSequence([seed, stream])``.

Optional cache: ``<data_root>/ml_on_quantum_experimental_data/simulated_noise_model/
<dataset>/<config_hash>/seed_<k>/data.npz`` plus ``manifest.json``. The data root
comes from ``--data-root`` / ``cfg["data_root"]``, else the ``DATA_DIR``
environment variable, else ``<repo>/data``. A hash mismatch fails loudly.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Callable

import numpy as np

from . import cluster_ising, fermions, renyi, spt, surface_code

logger = logging.getLogger(__name__)

PAPER_NAME = "ml_on_quantum_experimental_data"
SUBSTITUTE_SLUG = "simulated_noise_model"
# Bump when a generator changes so stale caches are never reused.
GENERATOR_VERSION = "2026-12-10.1"

STREAMS = {
    "train": 0,
    "validation": 1,
    "test": 2,
    "ssh": 3,
    "calibration": 4,
    "sop": 5,
    "shadows": 6,
    # Appended for the Phase 05 timing benchmark; existing ids (and caches) unchanged.
    "timing": 7,
}


def rng_for(seed: int, stream: str) -> np.random.Generator:
    return np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([int(seed), STREAMS[stream]]))
    )


def data_root(cfg: dict) -> Path:
    root = cfg.get("data_root") or os.environ.get("DATA_DIR")
    if not root:
        root = Path(__file__).resolve().parents[3] / "data"
    return Path(root)


def config_hash(generator_cfg: dict) -> str:
    payload = json.dumps(
        {"version": GENERATOR_VERSION, **generator_cfg}, sort_keys=True
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def cached(
    cfg: dict, dataset: str, generator_cfg: dict, seed: int, build: Callable[[], dict]
) -> tuple[dict, dict]:
    """Return ``(arrays, identity)``; read or write the cache when ``cfg['data']['cache']``."""
    digest = config_hash(generator_cfg)
    identity = {
        "name": f"{SUBSTITUTE_SLUG}/{dataset}",
        "config_hash": digest,
        "seed": int(seed),
        "generator_version": GENERATOR_VERSION,
    }
    use_cache = bool(cfg.get("data", {}).get("cache", False))
    folder = (
        data_root(cfg)
        / PAPER_NAME
        / SUBSTITUTE_SLUG
        / dataset
        / digest
        / f"seed_{seed}"
    )
    if use_cache and (folder / "manifest.json").exists():
        manifest = json.loads((folder / "manifest.json").read_text())
        if (
            manifest["config_hash"] != digest
            or manifest["generator_cfg"] != generator_cfg
        ):
            raise RuntimeError(f"cache manifest mismatch in {folder}")
        with np.load(folder / "data.npz") as handle:
            arrays = {key: handle[key] for key in handle.files}
        logger.info("DATASET_CACHE_HIT | dataset=%s | path=%s", dataset, folder)
        return arrays, {**identity, "cache": str(folder)}
    arrays = build()
    if use_cache:
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / "data.npz", **arrays)
        (folder / "manifest.json").write_text(
            json.dumps(
                {
                    "config_hash": digest,
                    "seed": int(seed),
                    "generator_cfg": generator_cfg,
                    "generator_version": GENERATOR_VERSION,
                },
                indent=2,
                sort_keys=True,
            )
        )
        logger.info("DATASET_CACHE_WRITTEN | dataset=%s | path=%s", dataset, folder)
    return arrays, identity


def _require(section: dict, *keys: str) -> None:
    missing = [k for k in keys if k not in section]
    if missing:
        raise KeyError(f"missing config keys: {missing}")


# ----------------------------------------------------------------- S1 regression
def regression_dataset(cfg: dict, seed: int) -> tuple[dict, dict]:
    """Noisy training data (raw + mitigated) and ED validation/test/SSH sets."""
    gen = cfg["data"]["regression"]
    _require(
        gen,
        "n_train",
        "n_validation",
        "n_test",
        "shots",
        "n_trajectories",
        "noise_scale",
        "ssh_intra",
        "ssh_inter",
        "eval_seed",
    )

    # Phase 04 adaptation: "photonic_merlin" generates the training labels on a
    # simulated linear-optical chip (lib/photonic_merlin.py). The key is absent
    # from the reproduction configs, so their cache hashes are unchanged.
    platform = gen.get("platform", "qubit_noise_model")
    if platform not in ("qubit_noise_model", "photonic_merlin"):
        raise ValueError(f"unknown regression platform {platform!r}")
    if platform == "photonic_merlin":
        _require(gen, "photonic")
        _require(gen["photonic"], "angle_error", "shots")

    def build() -> dict:
        rng_train = rng_for(seed, "train")
        x_train = rng_train.uniform(0, 2, (gen["n_train"], fermions.N_MODES - 1))
        if platform == "photonic_merlin":
            from . import photonic_merlin

            measured = photonic_merlin.measure_correlation_batch(
                x_train,
                gen["photonic"]["angle_error"],
                gen["photonic"]["shots"],
                rng_train,
            )
            raw, mitigated, kept = (
                measured.raw,
                measured.mitigated,
                measured.postselection_rate,
            )
            logger.info(
                "DATA_PROGRESS | dataset=regression_photonic | points=%d/%d",
                len(x_train),
                len(x_train),
            )
            x_train_iter = []
        else:
            noise = fermions.NoiseModel(scale=gen["noise_scale"])
            raw, mitigated, kept = [], [], []
            x_train_iter = x_train
        for index, x in enumerate(x_train_iter):
            measured = fermions.measure_correlation(
                x, noise, gen["shots"], gen["n_trajectories"], rng_train
            )
            raw.append(measured.raw)
            mitigated.append(measured.mitigated)
            kept.append(measured.postselection_rate)
            if (index + 1) % 20 == 0:
                logger.info(
                    "DATA_PROGRESS | dataset=regression | points=%d/%d",
                    index + 1,
                    len(x_train),
                )
        # Evaluation sets share one fixed seed across data seeds (paired comparisons).
        x_val = rng_for(gen["eval_seed"], "validation").uniform(
            0, 2, (gen["n_validation"], fermions.N_MODES - 1)
        )
        x_test = rng_for(gen["eval_seed"], "test").uniform(
            0, 2, (gen["n_test"], fermions.N_MODES - 1)
        )
        x_ssh = np.stack(
            [fermions.ssh_couplings(gen["ssh_intra"], w) for w in gen["ssh_inter"]]
        )
        return {
            "x_train": x_train,
            "c_train_raw": np.array(raw),
            "c_train_mitigated": np.array(mitigated),
            "c_train_exact": fermions.exact_correlation_batch(x_train),
            "postselection_rate": np.array(kept),
            "x_validation": x_val,
            "c_validation": fermions.exact_correlation_batch(x_val),
            "x_test": x_test,
            "c_test": fermions.exact_correlation_batch(x_test),
            "x_ssh": x_ssh,
            "c_ssh": fermions.exact_correlation_batch(x_ssh),
        }

    dataset = (
        "s1_regression" if platform == "qubit_noise_model" else "s1_regression_photonic"
    )
    arrays, identity = cached(cfg, dataset, gen, seed, build)
    if platform == "photonic_merlin":
        from . import photonic_merlin

        identity["photonic_hardware"] = photonic_merlin.hardware_fields(
            gen["photonic"]["angle_error"], gen["photonic"]["shots"]
        )
    return arrays, identity


# ------------------------------------------------------------------ S2 SPT data
def spt_dataset(cfg: dict, case: str, instance: int) -> tuple[dict, dict]:
    gen = cfg["data"]["spt"]
    _require(gen, "n_qubits", "n_per_phase", "n_snapshots", "noise_scale")
    generator_cfg = {**gen, "case": case}

    def build() -> dict:
        rng = rng_for(instance, "train")
        return spt.generate_case(
            case,
            gen["n_qubits"],
            gen["n_per_phase"],
            gen["n_snapshots"],
            gen["noise_scale"],
            rng,
            # Optional ablation key; absent in the primary configs so their
            # cache hashes are unchanged (primary behaviour = "phase").
            noise_mode=gen.get("noise_mode", "phase"),
            # Optional C4 sensitivity key, absent in the primary configs.
            none_gate_set=gen.get("none_gate_set", "haar"),
        )

    return cached(cfg, f"s2_spt_{case}", generator_cfg, instance, build)


# ---------------------------------------------------------- S3 cluster-Ising data
def cluster_ising_states(cfg: dict, seed: int) -> tuple[dict, dict]:
    """DMRG ground states at balanced random (h1, h2) points, with phase labels."""
    gen = cfg["data"]["cluster_ising"]
    _require(
        gen,
        "n_sites",
        "n_per_phase",
        "max_bond",
        "h1_range",
        "h2_range",
        "label_length",
        "label_threshold",
    )

    def build() -> dict:
        rng = rng_for(seed, "test")
        points, labels, sops, energies, sites = [], [], [], [], {}
        counts = {0: 0, 1: 0}
        attempts = 0
        while min(counts.values()) < gen["n_per_phase"]:
            attempts += 1
            if attempts > 50 * gen["n_per_phase"]:
                raise RuntimeError("could not balance cluster-Ising phases")
            h1 = rng.uniform(*gen["h1_range"])
            h2 = rng.uniform(*gen["h2_range"])
            tensors, energy = cluster_ising.ground_state(
                gen["n_sites"], h1, h2, gen["max_bond"]
            )
            sop = cluster_ising.bulk_string_order(tensors, gen["label_length"])
            label = int(sop > gen["label_threshold"])
            if counts[label] >= gen["n_per_phase"]:
                continue
            index = len(points)
            for site, tensor in enumerate(tensors):
                sites[f"state{index}_site{site}"] = tensor
            counts[label] += 1
            points.append((h1, h2))
            labels.append(label)
            sops.append(sop)
            energies.append(energy)
            logger.info(
                "DATA_PROGRESS | dataset=cluster_ising | state=%d | h1=%.3f | h2=%.3f | sop=%.3f | label=%d",
                index,
                h1,
                h2,
                sop,
                label,
            )
        return {
            "points": np.array(points),
            "labels": np.array(labels),
            "string_order": np.array(sops),
            "energies": np.array(energies),
            **sites,
        }

    return cached(cfg, "s3_cluster_ising", gen, seed, build)


def unpack_mps_states(
    arrays: dict, n_states: int, n_sites: int
) -> list[list[np.ndarray]]:
    return [
        [arrays[f"state{i}_site{s}"] for s in range(n_sites)] for i in range(n_states)
    ]


# ------------------------------------------------------------ S4 topological data
def topological_dataset(cfg: dict, seed: int) -> tuple[dict, dict]:
    gen = cfg["data"]["topological"]
    _require(gen, "distance", "depths", "n_per_phase", "n_snapshots", "noise_scale")

    def build() -> dict:
        rng = rng_for(seed, "train")
        return surface_code.generate_topological_dataset(
            gen["distance"],
            list(gen["depths"]),
            gen["n_per_phase"],
            gen["n_snapshots"],
            gen["noise_scale"],
            rng,
        )

    return cached(cfg, "s4_topological", gen, seed, build)


# ------------------------------------------------------------------ S5 Renyi data
def renyi_dataset(cfg: dict, seed: int) -> tuple[dict, dict]:
    gen = cfg["data"]["renyi"]
    _require(
        gen,
        "n_train_per_phase",
        "noise_scale",
        "tomography_shots",
        "mem_shots",
        "n_test_sets",
        "n_test_per_phase",
        "feature_noise",
        "layer_order",
    )

    def build() -> dict:
        rng = rng_for(seed, "train")
        response = renyi.calibrate_response(
            min(0.5, gen["noise_scale"] * spt.PM_BASE), gen["mem_shots"], rng
        )
        out: dict[str, np.ndarray] = {"mem_response": response}
        for phase in ("topological", "trivial"):
            feats = renyi.noisy_training_features(
                phase,
                gen["n_train_per_phase"],
                gen["noise_scale"],
                gen["tomography_shots"],
                response,
                rng,
                gen["layer_order"],
            )
            for key, value in feats.items():
                out[f"train_{phase}_{key}"] = value
        rng_test = rng_for(seed, "test")
        tests, test_labels = [], []
        for _ in range(gen["n_test_sets"]):
            x, y = renyi.test_features(
                gen["n_test_per_phase"],
                gen["feature_noise"],
                rng_test,
                gen["layer_order"],
            )
            tests.append(x)
            test_labels.append(y)
        out["test_features"] = np.stack(tests)
        out["test_labels"] = np.stack(test_labels)
        return out

    return cached(cfg, "s5_renyi", gen, seed, build)


# --------------------------------------------------------------- common loader
def build_dataloader(cfg: dict, split: str) -> list[tuple]:
    """Full-batch loader for the configured experiment's first seed.

    Every model here is a closed-form kernel method, so one batch is the whole
    split. Batches are tuples ``(inputs, targets)``:

    - ``regression``: ``(x (N, 11), C (N, 12, 12))``; train targets are the
      mitigated noisy matrices, validation/test/ssh targets are ED.
    - ``spt_classification``: ``(bits (S, T, n), labels (S,))`` for the first case.
    - ``topological``: ``(bits (S, T, d^2), labels (S,))``, topological vs trivial at
      the first depth.
    - ``renyi``: ``(features (S, 15), labels (S,))``.
    """
    experiment = cfg["experiment"]
    seed = cfg["seeds"][0]
    if experiment in ("regression", "calibration_regression"):
        arrays, _ = regression_dataset(cfg, seed)
        if split == "train":
            return [(arrays["x_train"], arrays["c_train_mitigated"])]
        return [(arrays[f"x_{split}"], arrays[f"c_{split}"])]
    if experiment == "spt_classification":
        arrays, _ = spt_dataset(cfg, cfg["cases"][0], seed)
        return [(arrays["bits"], arrays["labels"])]
    if experiment == "topological":
        arrays, _ = topological_dataset(cfg, seed)
        depth = cfg["data"]["topological"]["depths"][0]
        bits = np.concatenate(
            [arrays["topological_bits"], arrays[f"trivial_d{depth}_bits"]]
        )
        labels = np.concatenate(
            [
                np.ones(len(arrays["topological_bits"])),
                np.zeros(len(arrays[f"trivial_d{depth}_bits"])),
            ]
        )
        return [(bits, labels.astype(np.int64))]
    if experiment == "renyi":
        arrays, _ = renyi_dataset(cfg, seed)
        if split == "train":
            x = np.concatenate(
                [arrays["train_topological_mem"], arrays["train_trivial_mem"]]
            )
            y = np.concatenate(
                [
                    np.ones(len(arrays["train_topological_mem"])),
                    np.zeros(len(arrays["train_trivial_mem"])),
                ]
            )
            return [(x, y.astype(np.int64))]
        return [(arrays["test_features"][0], arrays["test_labels"][0])]
    raise ValueError(f"no dataloader for experiment {experiment!r}")
