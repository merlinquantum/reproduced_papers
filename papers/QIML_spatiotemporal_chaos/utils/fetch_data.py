"""Download the QIML datasets (or leading-axis subsets) from Zenodo record 16994052.

The record (concept DOI 10.5281/zenodo.16419085, linked by the paper) stores
each system as one C-ordered ``.npy`` array. Files larger than the subset budget
are fetched as a contiguous prefix along axis 0 using HTTP range requests, then
rewritten as a valid ``.npy`` with the reduced shape. Full files are checked
against the md5 published by Zenodo.

Usage (from the repository root)::

    python papers/QIML_spatiotemporal_chaos/utils/fetch_data.py
    python papers/QIML_spatiotemporal_chaos/utils/fetch_data.py --only ks
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ZENODO_RECORD_ID = 16994052
ZENODO_FILE_URL = "https://zenodo.org/api/records/{record}/files/{name}/content"

# Each entry: (dataset slug, source file, number of leading-axis entries to keep or
# None for the full file, local file name). Axis 0 is trajectories for KS/KF and
# independent cross-section series for the TCF training set.
DATASET_SUBSETS = [
    ("tcf", "reduced_data.npy", None, "reduced_data.npy"),
    ("ks", "KS_data.npy", 300, "KS_data_traj0000-0299.npy"),
    (
        "kf",
        "kf_2d_re1000_256_120seed.npy",
        40,
        "kf_2d_re1000_256_120seed_traj000-039.npy",
    ),
    (
        "tcf",
        "TCF_train_set_vxyz_s2_1_64.npy",
        8,
        "TCF_train_set_vxyz_s2_1_64_series00-07.npy",
    ),
]

CHUNK_BYTES = 64 * 1024 * 1024
PARALLEL_CONNECTIONS = 6


def fetch_range(url: str, start: int, end: int) -> bytes:
    """Return bytes ``start..end`` (inclusive) of ``url`` using curl with retries.

    Zenodo occasionally leaves a range request open without sending data, so a
    transfer slower than 50 kB/s for 60 s, or longer than 15 min, is aborted and
    retried.
    """
    completed = subprocess.run(
        [
            "curl",
            "-sSfL",
            "--retry",
            "8",
            "--retry-all-errors",
            "--connect-timeout",
            "30",
            "--speed-limit",
            "50000",
            "--speed-time",
            "60",
            "--max-time",
            "900",
            "-r",
            f"{start}-{end}",
            url,
        ],
        check=True,
        capture_output=True,
    )
    if len(completed.stdout) != end - start + 1:
        raise RuntimeError(
            f"Short read {len(completed.stdout)} for {url} [{start}, {end}]"
        )
    return completed.stdout


def parse_npy_header(raw: bytes) -> tuple[dict, int]:
    """Parse a version 1/2 ``.npy`` header and return (header dict, data offset)."""
    if raw[:6] != b"\x93NUMPY":
        raise ValueError("Not an .npy file")
    major = raw[6]
    if major == 1:
        header_len = struct.unpack("<H", raw[8:10])[0]
        offset = 10 + header_len
    else:
        header_len = struct.unpack("<I", raw[8:12])[0]
        offset = 12 + header_len
    header = ast.literal_eval(raw[offset - header_len : offset].decode("latin1"))
    return header, offset


def build_npy_header(descr: str, shape: tuple[int, ...]) -> bytes:
    """Build a version 1.0 ``.npy`` header padded to a 64-byte boundary."""
    text = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape!r}, }}"
    padded_len = ((10 + len(text) + 1 + 63) // 64) * 64
    text = text + " " * (padded_len - 10 - len(text) - 1) + "\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(text)) + text.encode("latin1")


def download(
    slug: str,
    source_name: str,
    keep_leading: int | None,
    local_name: str,
    data_root: Path,
) -> dict:
    """Download one file or leading-axis subset and return its provenance record."""
    url = ZENODO_FILE_URL.format(record=ZENODO_RECORD_ID, name=source_name)
    header, data_offset = parse_npy_header(fetch_range(url, 0, 4095))
    if header["fortran_order"]:
        raise ValueError(
            f"{source_name} is Fortran-ordered; prefix subsetting is invalid"
        )
    shape = tuple(header["shape"])
    itemsize = int(header["descr"][-1])
    row_bytes = itemsize
    for dim in shape[1:]:
        row_bytes *= dim
    rows = shape[0] if keep_leading is None else keep_leading
    if rows > shape[0]:
        raise ValueError(f"Requested {rows} rows but {source_name} has {shape[0]}")
    payload_bytes = rows * row_bytes
    new_shape = (rows,) + shape[1:]

    target_dir = data_root / slug
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / local_name
    partial = target.with_suffix(".npy.part")
    new_header = build_npy_header(header["descr"], new_shape)
    if target.exists() and target.stat().st_size == len(new_header) + payload_bytes:
        print(f"[{local_name}] already complete, skipping download", flush=True)
        return provenance_record(
            target,
            url,
            header,
            data_offset,
            shape,
            rows,
            payload_bytes,
            new_shape,
            keep_leading,
        )
    with open(partial, "wb") as handle:
        handle.write(new_header)
        handle.truncate(len(new_header) + payload_bytes)

    chunks = [
        (start, min(start + CHUNK_BYTES, payload_bytes) - 1)
        for start in range(0, payload_bytes, CHUNK_BYTES)
    ]

    def write_chunk(bounds: tuple[int, int]) -> None:
        start, end = bounds
        block = fetch_range(url, data_offset + start, data_offset + end)
        with open(partial, "r+b") as out:
            out.seek(len(new_header) + start)
            out.write(block)

    with ThreadPoolExecutor(PARALLEL_CONNECTIONS) as pool:
        for index, _ in enumerate(pool.map(write_chunk, chunks), 1):
            print(f"[{local_name}] chunk {index}/{len(chunks)}", flush=True)
    partial.rename(target)
    return provenance_record(
        target,
        url,
        header,
        data_offset,
        shape,
        rows,
        payload_bytes,
        new_shape,
        keep_leading,
    )


def provenance_record(
    target: Path,
    url: str,
    header: dict,
    data_offset: int,
    shape: tuple[int, ...],
    rows: int,
    payload_bytes: int,
    new_shape: tuple[int, ...],
    keep_leading: int | None,
) -> dict:
    """Hash a downloaded file and return its provenance record."""
    sha256 = hashlib.sha256()
    md5 = hashlib.md5()
    with open(target, "rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            sha256.update(block)
            md5.update(block)
    return {
        "slug": target.parent.name,
        "source_url": url,
        "source_shape": list(shape),
        "dtype": header["descr"],
        "source_data_offset": data_offset,
        "rows_kept": rows,
        "fraction_axis0": rows / shape[0],
        "byte_range": [data_offset, data_offset + payload_bytes - 1],
        "local_path": str(target),
        "local_shape": list(new_shape),
        "local_md5": md5.hexdigest(),
        "local_sha256": sha256.hexdigest(),
        "full_file": keep_leading is None or rows == shape[0],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--only", choices=["ks", "kf", "tcf"], help="Fetch one dataset slug only."
    )
    repo_root = Path(__file__).resolve().parents[3]
    parser.add_argument(
        "--data-root",
        type=Path,
        default=repo_root / "data" / "QIML_spatiotemporal_chaos",
    )
    args = parser.parse_args()

    manifest = (
        args.data_root / f"download_manifest{'_' + args.only if args.only else ''}.json"
    )
    records = []
    for slug, source_name, keep_leading, local_name in DATASET_SUBSETS:
        if args.only and slug != args.only:
            continue
        records.append(
            download(slug, source_name, keep_leading, local_name, args.data_root)
        )
        print(json.dumps(records[-1], indent=2), flush=True)
        manifest.write_text(
            json.dumps({"zenodo_record": ZENODO_RECORD_ID, "files": records}, indent=2)
        )
    print(f"Manifest written to {manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
