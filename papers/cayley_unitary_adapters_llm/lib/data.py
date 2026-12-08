"""Training-mix token cache and dataloaders.

The paper trains on a 2B-token web/instruction mix (Methods, "Training
procedure"). We rebuild the same 10-source mix from one pinned shard per
source under ``data/cayley_unitary_adapters_llm/training_mix/`` (reduced
scope, LOG.md Data Acquisition Log) at the paper's weights:

38% FineWeb-Edu, 22% Wikipedia-en, 20% DCLM-Edu, 7% smoltalk, 4% FineMath,
3% UltraChat-200K, 2% Cosmopedia v2, 2% Infi(MM)-WebMath, 1% SQuAD,
1% BoolQ-train.

Each source contributes ``round(weight * total_tokens)`` tokens without
repeating documents (a source that runs out raises an error instead of being
silently repeated). Documents are tokenised with the backbone tokenizer
(``add_special_tokens=True``, i.e. Llama's BOS is kept), each followed by the
tokenizer's EOS token, shuffled across sources with a fixed seed,
concatenated and packed into fixed-length sequences. The first
``validation_sequences`` packed sequences form a held-out split used only for
in-training loss monitoring; WikiText and the benchmarks are evaluated
through lm-eval (``lib/evaluation.py``).

Text rendering of structured sources is not specified by the paper
(LOG.md R9) and is inferred here: chat data as ``User:``/``Assistant:``
turns (SmolLM2-135M has no chat template), SQuAD as context + question +
answer, BoolQ as passage + question + yes/no.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import PreTrainedTokenizerBase

from .config_access import require

logger = logging.getLogger(__name__)

PAPER_DATA_DIRNAME = "cayley_unitary_adapters_llm"


def _plain_text(row: dict) -> str:
    return row["text"]


def _chat_text(row: dict) -> str:
    names = {"user": "User", "assistant": "Assistant", "system": "System"}
    return "\n\n".join(
        f"{names.get(turn['role'], turn['role'].capitalize())}: {turn['content']}"
        for turn in row["messages"]
    )


def _squad_text(row: dict) -> str:
    answer = row["answers"]["text"][0] if row["answers"]["text"] else ""
    return (
        f"{row['title']}\n\n{row['context']}\n\nQuestion: {row['question']}\n"
        f"Answer: {answer}"
    )


def _boolq_text(row: dict) -> str:
    question = row["question"].strip()
    if not question.endswith("?"):
        question += "?"
    return (
        f"{row['passage']}\n\nQuestion: {question}\n"
        f"Answer: {'yes' if row['answer'] else 'no'}"
    )


# source name -> (glob under training_mix/, columns to read, text renderer)
SOURCES: dict[str, tuple[str, tuple[str, ...], Callable[[dict], str]]] = {
    "fineweb_edu": ("fineweb-edu/**/*.parquet", ("text",), _plain_text),
    "wikipedia_en": ("wikipedia-en/**/*.parquet", ("text",), _plain_text),
    "dclm_edu": ("dclm-edu/**/*.parquet", ("text",), _plain_text),
    "smoltalk": ("smoltalk/**/*.parquet", ("messages",), _chat_text),
    "finemath": ("finemath-3plus/**/*.parquet", ("text",), _plain_text),
    "ultrachat_200k": ("ultrachat_200k/**/*.parquet", ("messages",), _chat_text),
    "cosmopedia_v2": ("cosmopedia-v2/**/*.parquet", ("text",), _plain_text),
    "infiwebmath": ("infiwebmath-3plus/**/*.parquet", ("text",), _plain_text),
    "squad": (
        "squad/**/*.parquet",
        ("title", "context", "question", "answers"),
        _squad_text,
    ),
    "boolq_train": (
        "boolq-train/**/*.parquet",
        ("question", "passage", "answer"),
        _boolq_text,
    ),
}


def paper_data_dir(cfg: dict) -> Path:
    """Return ``<data_root>/cayley_unitary_adapters_llm`` (must exist)."""
    path = Path(require(cfg, "data_root")) / PAPER_DATA_DIRNAME
    if not path.is_dir():
        raise FileNotFoundError(
            f"Paper data directory {path} not found. Set --data-root or DATA_DIR, or "
            "download it with data/cayley_unitary_adapters_llm/sources/download_manifest.sh "
            "(README, Data section)"
        )
    return path


def _iter_documents(
    files: list[Path],
    columns: tuple[str, ...],
    render: Callable[[dict], str],
    rng: np.random.Generator,
) -> Iterator[str]:
    """Yield documents in a seeded order: shuffled row groups, shuffled rows."""
    units = [
        (path, group)
        for path in files
        for group in range(pq.ParquetFile(path).num_row_groups)
    ]
    for unit_index in rng.permutation(len(units)):
        path, group = units[unit_index]
        table = pq.ParquetFile(path).read_row_group(group, columns=list(columns))
        rows = table.to_pylist()
        for row_index in rng.permutation(len(rows)):
            text = render(rows[row_index])
            if text and text.strip():
                yield text


def _tokenize_source(
    name: str,
    mix_dir: Path,
    target_tokens: int,
    tokenizer: PreTrainedTokenizerBase,
    rng: np.random.Generator,
    tokenize_batch: int = 256,
) -> tuple[list[np.ndarray], int]:
    """Tokenise documents of one source until ``target_tokens`` are collected."""
    pattern, columns, render = SOURCES[name]
    files = sorted(mix_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(
            f"No parquet files for source {name!r} ({mix_dir}/{pattern}); "
            "download the training mix first (README, Data section)"
        )
    eos = tokenizer.eos_token_id
    documents: list[np.ndarray] = []
    collected = 0
    pending: list[str] = []

    def flush() -> None:
        nonlocal collected
        encoded = tokenizer(pending, add_special_tokens=True)["input_ids"]
        for ids in encoded:
            if collected >= target_tokens:
                break
            array = np.asarray([*ids, eos], dtype=np.uint32)
            documents.append(array)
            collected += array.size
        pending.clear()

    for text in _iter_documents(files, columns, render, rng):
        pending.append(text)
        if len(pending) >= tokenize_batch:
            flush()
            if collected >= target_tokens:
                break
    if pending and collected < target_tokens:
        flush()
    if collected < target_tokens:
        raise ValueError(
            f"Source {name!r} ran out of documents: {collected} < {target_tokens} tokens "
            "needed. Lower data.total_tokens instead of repeating documents."
        )
    # Trim the last document so the source contributes exactly its share.
    overflow = collected - target_tokens
    if overflow:
        documents[-1] = documents[-1][: documents[-1].size - overflow]
    return documents, len(documents)


def cache_key(data_cfg: dict, tokenizer_name: str) -> str:
    """Stable hash of everything that determines the token cache."""
    payload = json.dumps(
        {
            "tokenizer": tokenizer_name,
            "mix_weights": data_cfg["mix_weights"],
            "total_tokens": int(data_cfg["total_tokens"]),
            "seq_len": int(data_cfg["seq_len"]),
            "seed": int(data_cfg["seed"]),
            "renderer_version": 1,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def build_token_cache(
    cfg: dict, tokenizer: PreTrainedTokenizerBase, tokenizer_name: str
) -> tuple[np.ndarray, dict]:
    """Create (or reuse) the packed token array for the configured mix.

    Parameters
    ----------
    cfg : dict
        Resolved config; uses ``data.*`` and ``data_root``.
    tokenizer : transformers.PreTrainedTokenizerBase
        Backbone tokenizer.
    tokenizer_name : str
        Identifier of the tokenizer (the backbone ``path``), part of the
        cache key.

    Returns
    -------
    tuple
        ``(sequences, metadata)``; ``sequences`` has shape
        ``(n_sequences, seq_len)`` and dtype uint32.
    """
    data_cfg = require(cfg, "data")
    weights = {k: float(v) for k, v in require(data_cfg, "mix_weights").items()}
    unknown = set(weights) - set(SOURCES)
    if unknown:
        raise KeyError(f"Unknown training-mix sources: {sorted(unknown)}")
    if abs(sum(weights.values()) - 1.0) > 1e-6:
        raise ValueError(f"data.mix_weights must sum to 1, got {sum(weights.values())}")
    total_tokens = int(require(data_cfg, "total_tokens"))
    seq_len = int(require(data_cfg, "seq_len"))
    seed = int(require(data_cfg, "seed"))

    base_dir = paper_data_dir(cfg)
    cache_dir = base_dir / require(data_cfg, "cache_dirname")
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = cache_key(data_cfg, tokenizer_name)
    tokens_path = cache_dir / f"mix_{key}.npy"
    meta_path = cache_dir / f"mix_{key}.json"
    if tokens_path.exists() and meta_path.exists():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        logger.info(
            "Reusing token cache %s (%d sequences)",
            tokens_path.name,
            metadata["n_sequences"],
        )
        return np.load(tokens_path, mmap_mode="r"), metadata

    rng = np.random.default_rng(seed)
    mix_dir = base_dir / "training_mix"
    all_documents: list[np.ndarray] = []
    per_source: dict[str, dict] = {}
    for name in sorted(weights):
        target = int(round(weights[name] * total_tokens))
        if target == 0:
            continue
        documents, n_docs = _tokenize_source(name, mix_dir, target, tokenizer, rng)
        all_documents.extend(documents)
        per_source[name] = {
            "tokens": target,
            "documents": n_docs,
            "weight": weights[name],
        }
        logger.info(
            "Tokenised source %s: %d tokens from %d documents", name, target, n_docs
        )

    order = rng.permutation(len(all_documents))
    stream = np.concatenate([all_documents[i] for i in order])
    n_sequences = stream.size // seq_len
    sequences = stream[: n_sequences * seq_len].reshape(n_sequences, seq_len)
    np.save(tokens_path, sequences)
    metadata = {
        "cache_key": key,
        "tokenizer": tokenizer_name,
        "total_tokens_requested": total_tokens,
        "total_tokens_packed": int(n_sequences * seq_len),
        "dropped_tail_tokens": int(stream.size - n_sequences * seq_len),
        "seq_len": seq_len,
        "n_sequences": int(n_sequences),
        "seed": seed,
        "per_source": per_source,
        "eos_token_id": int(tokenizer.eos_token_id),
        "sha256": hashlib.sha256(sequences.tobytes()).hexdigest(),
    }
    meta_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    logger.info(
        "Wrote token cache %s: %d sequences x %d",
        tokens_path.name,
        n_sequences,
        seq_len,
    )
    return sequences, metadata


def split_sequences(sequences: np.ndarray, data_cfg: dict, split: str) -> np.ndarray:
    """Return the ``train`` or ``validation`` part of the packed sequences."""
    n_validation = int(require(data_cfg, "validation_sequences"))
    if n_validation >= sequences.shape[0]:
        raise ValueError(
            f"validation_sequences={n_validation} leaves no training data "
            f"({sequences.shape[0]} packed sequences)"
        )
    if split == "validation":
        return sequences[:n_validation]
    if split == "train":
        return sequences[n_validation:]
    raise ValueError(f"split must be 'train' or 'validation', got {split!r}")


def build_dataloader(
    cfg: dict,
    split: str,
    tokenizer: PreTrainedTokenizerBase,
    tokenizer_name: str,
) -> DataLoader:
    """Dataloader over packed training-mix sequences.

    Parameters
    ----------
    cfg : dict
        Resolved config (``data``, ``training.micro_batch_size``, ``seed``).
    split : {"train", "validation"}
        Held-out validation sequences come first in the packed array.
    tokenizer : transformers.PreTrainedTokenizerBase
        Backbone tokenizer used to build the cache.
    tokenizer_name : str
        Cache-key identifier of the tokenizer.

    Returns
    -------
    torch.utils.data.DataLoader
        Batches are 1-tuples ``(input_ids,)`` with ``input_ids`` of shape
        ``(micro_batch_size, seq_len)`` and dtype int64. The training split is
        shuffled with a generator seeded by the run ``seed``.

    Notes
    -----
    ``data.seed`` fixes the corpus composition (which documents, packing);
    the run ``seed`` fixes the presentation order. The Cayley adapter starts
    deterministically at Q = I, so the data order is the main source of
    seed-to-seed variance, and every method sees the same order for a given
    seed (fair-baseline control).
    """
    sequences, _ = build_token_cache(cfg, tokenizer, tokenizer_name)
    data_cfg = require(cfg, "data")
    selected = split_sequences(sequences, data_cfg, split)
    dataset = TensorDataset(torch.from_numpy(np.asarray(selected, dtype=np.int64)))
    generator = torch.Generator().manual_seed(int(require(cfg, "seed")))
    return DataLoader(
        dataset,
        batch_size=int(require(cfg, "training.micro_batch_size")),
        shuffle=(split == "train"),
        drop_last=(split == "train"),
        generator=generator,
    )
