"""Work sharing between concurrent sweeps: claims, ordering, skipping, coverage."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

from common import PROJECT_DIR, REPO_ROOT, load_runtime_ready_config
from lib.work_sharing import (
    ClaimOwner,
    StudyClaims,
    claim_path,
    done_path,
    in_feature_window,
    order_studies,
    release_orphan_claims,
)


def _owner(job_id: str, restart: int = 0) -> ClaimOwner:
    return ClaimOwner(job_id, restart, "host", 1, "run", "cpu")


def _fake_study(num_features: int, num_layers: int | None):
    return SimpleNamespace(
        dataset=SimpleNamespace(num_features=num_features), num_layers=num_layers
    )


def test_feature_window_is_inclusive_and_open_ended():
    assert in_feature_window(13, 13, None)
    assert in_feature_window(15, None, 15)
    assert not in_feature_window(12, 13, 15)
    assert not in_feature_window(16, 13, 15)
    assert in_feature_window(4, None, None)


def test_cost_orders_sort_by_width_then_layers_then_index():
    pairs = [
        (0, _fake_study(15, 1)),
        (1, _fake_study(5, 8)),
        (2, _fake_study(15, 8)),
        (3, _fake_study(5, None)),
        (4, _fake_study(5, 8)),
    ]
    assert [i for i, _ in order_studies(pairs, "index")] == [0, 1, 2, 3, 4]
    assert [i for i, _ in order_studies(pairs, "cost_ascending")] == [3, 1, 4, 0, 2]
    assert [i for i, _ in order_studies(pairs, "cost_descending")] == [2, 0, 1, 4, 3]


def test_a_claim_is_exclusive_and_orphans_are_released(tmp_path):
    claims_dir = tmp_path / "claims"
    cpu = StudyClaims(claims_dir, _owner("100"))
    gpu = StudyClaims(claims_dir, _owner("200"))

    assert cpu.claim(0, "study-0") is None
    assert gpu.claim(0, "study-0")["job_id"] == "100"
    assert gpu.claim(1, "study-1") is None
    assert cpu.claim(2, "study-2") is None
    cpu.mark_done(0, "study-0")
    # Job 100 ended; job 200 still runs. Study 0 is done, study 2 is orphaned.
    released = release_orphan_claims(claims_dir, live_job_ids=["200"])
    assert released == [2]
    assert claim_path(claims_dir, 0).exists() and done_path(claims_dir, 0).exists()
    assert claim_path(claims_dir, 1).exists()
    assert not claim_path(claims_dir, 2).exists()

    # A requeued job releases the claims of its earlier incarnation only.
    requeued = StudyClaims(claims_dir, _owner("200", restart=1))
    assert requeued.claim(3, "study-3") is None
    released = release_orphan_claims(
        claims_dir, live_job_ids=["200"], current_job_id="200", current_restart=1
    )
    assert released == [1]
    assert claim_path(claims_dir, 3).exists()


def test_planned_indices_follow_the_feature_window():
    from lib.runner import planned_study_count, planned_study_indices

    cfg = load_runtime_ready_config()
    cfg["datasets"] = [
        {"family": "friedman", "variables": [5, 6, 7], "generation_seed": 0}
    ]
    total = planned_study_count(cfg)
    assert planned_study_indices(cfg) == list(range(total))
    cfg["work_sharing"]["min_features"] = 6
    wide = planned_study_indices(cfg)
    # Defaults per width: 1 circuit x 1 layer x 2 kernels x 2 methods = 4
    # quantum studies, listed first for all widths, then 2 classical baselines.
    assert total == 3 * 4 + 3 * 2
    assert wide == list(range(4, 12)) + list(range(14, 18))


def _tiny_config(tmp_path: Path) -> dict:
    cfg = load_runtime_ready_config()
    cfg["data_root"] = str(REPO_ROOT / "data")
    cfg["hpo"]["n_trials"] = 1
    return cfg


def test_runner_skips_finished_and_claimed_studies(tmp_path):
    from lib import runner

    cfg = _tiny_config(tmp_path)
    datasets, _ = runner._load_datasets(
        cfg, runner.resolve_seeds(cfg["seeds"])["split"]
    )
    studies = runner.enumerate_studies(cfg, datasets)
    assert len(studies) == 6

    earlier = tmp_path / "earlier_sweep" / "shard_0000" / "run_1"
    earlier.mkdir(parents=True)
    (earlier / "results.jsonl").write_text(
        json.dumps({"study_id": studies[0].study_id, "study_index": 0}) + "\n",
        encoding="utf-8",
    )
    claims_dir = tmp_path / "claims"
    StudyClaims(claims_dir, _owner("other-job")).claim(1, studies[1].study_id)
    cfg["work_sharing"].update(
        skip_studies_in=[str(tmp_path / "earlier_sweep")],
        claims_dir=str(claims_dir),
        order="cost_descending",
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    runner.train_and_evaluate(cfg, run_dir)

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["skipped"] == {"finished_elsewhere": 1, "claimed": 1}
    ran = sorted(row["study_index"] for row in metrics["studies"])
    assert ran == [2, 3, 4, 5]
    for index in ran:
        assert done_path(claims_dir, index).exists()
    assert not done_path(claims_dir, 1).exists()


def test_worker_environment_sets_threads_and_glibc_allocator():
    """Workers get one thread each and glibc mmap off, unless set by the caller."""
    sys.path.insert(0, str(PROJECT_DIR / "utils"))
    import run_shards

    environment = run_shards.worker_environment({"PATH": "/bin"}, 1)
    assert environment["PATH"] == "/bin"
    assert environment["OMP_NUM_THREADS"] == "1"
    assert environment["MALLOC_MMAP_MAX_"] == "0"
    assert int(environment["MALLOC_TRIM_THRESHOLD_"]) >= 2**32

    caller_choice = run_shards.worker_environment({"MALLOC_MMAP_MAX_": "65536"}, 2)
    assert caller_choice["MALLOC_MMAP_MAX_"] == "65536"
    assert caller_choice["MKL_NUM_THREADS"] == "2"


def test_two_queue_sweeps_share_one_claims_directory(tmp_path, monkeypatch):
    """A second job on the same claims directory repeats nothing."""
    sys.path.insert(0, str(PROJECT_DIR / "utils"))
    import run_shards
    import sweep_coverage

    monkeypatch.setattr(run_shards, "POLL_SECONDS", 0.5)
    claims_dir = tmp_path / "claims"
    first, second = tmp_path / "first", tmp_path / "second"
    common_arguments = [
        "--config",
        "configs/sweep_smoke.json",
        "--n-trials",
        "1",
        "--claims-dir",
        str(claims_dir),
    ]
    exit_first = run_shards.main(
        ["--sweep-dir", str(first), "--workers", "2", "--study-order", "cost_ascending"]
        + common_arguments
    )
    exit_second = run_shards.main(
        [
            "--sweep-dir",
            str(second),
            "--workers",
            "1",
            "--study-order",
            "cost_descending",
        ]
        + common_arguments
    )

    assert exit_first == 0 and exit_second == 0
    first_summary = json.loads((first / "summary.json").read_text(encoding="utf-8"))
    second_summary = json.loads((second / "summary.json").read_text(encoding="utf-8"))
    assert first_summary["observed_studies"] == 6
    assert first_summary["duplicated_study_indices"] == []
    assert second_summary["observed_studies"] == 0
    assert second_summary["done_by_other_jobs"] == 6
    cfg = load_runtime_ready_config()
    report = sweep_coverage.coverage(cfg, [first, second], 0, claims_dir)
    assert report["complete"]
    assert report["finished_studies"] == 6
