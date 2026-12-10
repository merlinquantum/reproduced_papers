"""Two-pass subset extraction from GoiEner imp-pre.tzst (Zenodo 7362094).

Pass 1: among residential (CNAE 9820) customers whose metadata span covers
winter 2017/18, find series with all 1488 hourly values present and not
imputed between 2017-12-01 01:00 and 2018-02-01 00:00 (end-of-interval stamps).
Shuffle eligible IDs (sorted, random.Random(0)); keep the first POOL_SIZE that
pass. Pass 2: write those original CSV files unchanged.

Version-controlled copy of the acquisition script used once in Phase 1 (originally
`data/kqrc_qgp_energy_forecasting/sources/select_goiener_subset.py`, gitignored); only
reformatted by ruff. Needs `zstandard` (acquisition only, not in requirements.txt).
Usage: python utils/select_goiener_subset.py <imp-pre.tzst> <metadata.csv> <out_dir> 500
"""

import csv
import hashlib
import json
import random
import sys
import tarfile
from pathlib import Path

import zstandard

archive, metadata_csv, out_dir, pool_size = (
    Path(sys.argv[1]),
    Path(sys.argv[2]),
    Path(sys.argv[3]),
    int(sys.argv[4]),
)
WINDOW_START, WINDOW_END, EXPECTED_HOURS = (
    "2017-12-01 01:00:00",
    "2018-02-01 00:00:00",
    1488,
)

rows = list(csv.DictReader(open(metadata_csv, encoding="utf-8")))
eligible = sorted(
    r["user"]
    for r in rows
    if r["cnae"] == "9820"
    and r["start_date"] <= "2017-12-01"
    and r["end_date"] >= "2018-02-01"
)
rng = random.Random(0)
order = eligible[:]
rng.shuffle(order)
rank = {user: i for i, user in enumerate(order)}


def members(path):
    fh = open(path, "rb")
    reader = zstandard.ZstdDecompressor().stream_reader(fh)
    with tarfile.open(fileobj=reader, mode="r|") as tar:
        for m in tar:
            if m.isfile() and m.name.endswith(".csv"):
                user = Path(m.name).stem
                if user in rank:
                    yield m, user, tar.extractfile(m).read()
    fh.close()


passing, n_seen, n_total_csv_eligible = [], 0, 0
reasons = {"missing_hours": 0, "imputed_hours": 0}
for _member, user, data in members(archive):
    n_total_csv_eligible += 1
    window = [
        line.split(",")
        for line in data.decode().splitlines()[1:]
        if WINDOW_START <= line[:19] <= WINDOW_END
    ]
    if len({w[0] for w in window}) != EXPECTED_HOURS:
        reasons["missing_hours"] += 1
        continue
    if any(w[2] != "0" for w in window):
        reasons["imputed_hours"] += 1
        continue
    passing.append(user)
selected = sorted(passing, key=rank.get)[:pool_size]
selected_set = set(selected)
print(
    f"eligible_metadata={len(eligible)} in_archive={n_total_csv_eligible} passing={len(passing)} rejected={reasons} selected={len(selected)}"
)

out_dir.mkdir(parents=True, exist_ok=True)
sums = []
for _member, user, data in members(archive):
    if user in selected_set:
        (out_dir / f"{user}.csv").write_bytes(data)
        sums.append((hashlib.sha256(data).hexdigest(), f"{user}.csv"))
manifest = {
    "source": "https://doi.org/10.5281/zenodo.7362094 (imp-pre.tzst, md5 77d549a1dd9fec438505930750e712db)",
    "selection": {
        "cnae": "9820",
        "metadata_span_covers": ["2017-12-01", "2018-02-01"],
        "window_end_of_interval": [WINDOW_START, WINDOW_END],
        "expected_hours": EXPECTED_HOURS,
        "require_no_missing_and_no_imputed_in_window": True,
        "shuffle": "sorted(eligible user ids) shuffled by random.Random(0); first pool_size passing kept",
        "pool_size": pool_size,
    },
    "counts": {
        "eligible_metadata": len(eligible),
        "eligible_in_archive": n_total_csv_eligible,
        "passing_window_check": len(passing),
        "rejected": reasons,
        "selected": len(selected),
    },
    "selected_users_in_rank_order": selected,
}
(out_dir.parent / "subset_manifest.json").write_text(json.dumps(manifest, indent=2))
(out_dir.parent / "SHA256SUMS.txt").write_text(
    "".join(f"{h}  imp_csv/{n}\n" for h, n in sorted(sums, key=lambda x: x[1]))
)
