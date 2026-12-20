"""Regression checks for the chapter 2 tokenizer/model handoff."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from llm101.baseline import CHINESE_SAMPLE, ENGLISH_SAMPLE
from llm101.model import GPTConfig, TinyGPT
from llm101.tokenizer import BPETokenizer

DATA_DIR = Path(__file__).resolve().parent / "data"
GOLDEN_PATH = DATA_DIR / "ch01-logits.json"
SAMPLES_DIR = Path(__file__).resolve().parents[1] / "samples"


def _small_config(vocab_size: int) -> GPTConfig:
    return GPTConfig(
        vocab_size=vocab_size,
        d_model=16,
        n_layers=2,
        n_heads=2,
        d_ff=32,
        max_seq_len=16,
    )


def _load_training_texts() -> list[str]:
    texts: list[str] = []
    for name in ("english.txt", "chinese.txt"):
        texts.extend((SAMPLES_DIR / name).read_text(encoding="utf-8").splitlines())
    return texts


@pytest.fixture(scope="module")
def tokenizer() -> BPETokenizer:
    return BPETokenizer.train(_load_training_texts(), 512, min_frequency=2)


def test_fixed_id_logits_with_exact_gelu() -> None:
    """The old golden still matches; the only intended change is exact GELU."""
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    config = GPTConfig(**golden["config"])
    model = TinyGPT(config, generator=torch.Generator().manual_seed(golden["seed"]))

    logits = model.forward(torch.tensor([golden["ids"]], dtype=torch.long))

    assert list(logits.shape) == golden["shape"]
    torch.testing.assert_close(
        logits,
        torch.tensor(golden["logits"]),
        atol=1e-6,
        rtol=0,
    )


def test_new_vocab_forward_shape(tokenizer: BPETokenizer) -> None:
    """The tokenizer ids feed the model and produce [1, T, V] logits."""
    config = _small_config(tokenizer.vocab_size)
    model = TinyGPT(config, generator=torch.Generator().manual_seed(7))

    for text in (ENGLISH_SAMPLE, CHINESE_SAMPLE):
        ids = tokenizer.encode(text)
        logits = model.forward(torch.tensor([ids], dtype=torch.long))

        assert ids
        assert len(ids) <= config.max_seq_len
        assert logits.shape == (1, len(ids), tokenizer.vocab_size)
        assert torch.isfinite(logits).all()


def test_parameter_count_after_vocab_change(tokenizer: BPETokenizer) -> None:
    """Only the token embedding grows: 5,824 + (512 - 68) * 16 = 12,928."""
    model = TinyGPT(
        _small_config(tokenizer.vocab_size),
        generator=torch.Generator().manual_seed(7),
    )
    count = sum(parameter.numel() for parameter in model.parameters())

    assert tokenizer.vocab_size == 512
    assert count == 5_824 + (tokenizer.vocab_size - 68) * 16
    assert count == 12_928


def test_vocab_sizes_agree(tokenizer: BPETokenizer) -> None:
    """The model config and every encoded id use the same vocabulary."""
    config = _small_config(tokenizer.vocab_size)
    ids = tokenizer.encode(ENGLISH_SAMPLE, add_bos=True, add_eos=True)

    assert config.vocab_size == tokenizer.vocab_size
    assert all(0 <= token_id < config.vocab_size for token_id in ids)
    assert tokenizer.vocabulary[tokenizer.unk_id] == "<unk>"
    assert tokenizer.vocabulary[tokenizer.bos_id] == "<bos>"
    assert tokenizer.vocabulary[tokenizer.eos_id] == "<eos>"


def test_out_of_range_id_rejected(tokenizer: BPETokenizer) -> None:
    """An id equal to V is rejected by the embedding lookup."""
    model = TinyGPT(
        _small_config(tokenizer.vocab_size),
        generator=torch.Generator().manual_seed(7),
    )

    with pytest.raises(IndexError, match="vocabulary"):
        model.forward(torch.tensor([[tokenizer.bos_id, tokenizer.vocab_size]]))
