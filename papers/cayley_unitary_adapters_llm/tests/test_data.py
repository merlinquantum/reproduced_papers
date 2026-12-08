"""Training-mix rendering, splitting and the one-batch dataloader check."""

from __future__ import annotations

import numpy as np
import pytest
from cayley_unitary_adapters_llm.lib.data import (
    SOURCES,
    _boolq_text,
    _chat_text,
    _squad_text,
    build_dataloader,
    split_sequences,
)
from common import PAPER_DATA_DIR, SMOLLM2_DIR, load_runtime_ready_config

requires_data = pytest.mark.skipif(
    not (PAPER_DATA_DIR / "training_mix").is_dir() or not SMOLLM2_DIR.is_dir(),
    reason="paper data not downloaded into data/cayley_unitary_adapters_llm (README, Data section)",
)


def test_mix_sources_cover_the_paper_weights():
    cfg = load_runtime_ready_config()
    weights = cfg["data"]["mix_weights"]
    assert set(weights) == set(SOURCES)
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["fineweb_edu"] == 0.38 and weights["wikipedia_en"] == 0.22


def test_structured_sources_render_to_text():
    chat = _chat_text(
        {
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
            ]
        }
    )
    assert chat == "User: Hi\n\nAssistant: Hello"
    squad = _squad_text(
        {
            "title": "T",
            "context": "C",
            "question": "Q?",
            "answers": {"text": ["A"], "answer_start": [0]},
        }
    )
    assert squad.endswith("Question: Q?\nAnswer: A")
    boolq = _boolq_text({"passage": "P", "question": "is it", "answer": True})
    assert boolq.endswith("Question: is it?\nAnswer: yes")


def test_split_sequences_holds_out_the_first_sequences():
    sequences = np.arange(40).reshape(10, 4)
    data_cfg = {"validation_sequences": 3}
    assert split_sequences(sequences, data_cfg, "validation").shape == (3, 4)
    assert split_sequences(sequences, data_cfg, "train")[0, 0] == 12
    with pytest.raises(ValueError):
        split_sequences(sequences, {"validation_sequences": 10}, "train")


@requires_data
def test_one_batch_dataloader_check_on_the_smoke_config():
    from cayley_unitary_adapters_llm.lib.backbone import load_tokenizer

    cfg = load_runtime_ready_config()
    tokenizer = load_tokenizer(cfg["data_root"], cfg["backbone"])
    loader = build_dataloader(cfg, "train", tokenizer, cfg["backbone"]["path"])
    batch = next(iter(loader))
    expected = (cfg["training"]["micro_batch_size"], cfg["data"]["seq_len"])
    assert batch[0].shape == expected, batch[0].shape
    assert int(batch[0].max()) < tokenizer.vocab_size + len(tokenizer.get_added_vocab())
    validation = build_dataloader(cfg, "validation", tokenizer, cfg["backbone"]["path"])
    assert len(validation.dataset) == cfg["data"]["validation_sequences"]
