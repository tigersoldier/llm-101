"""Tests for the tokenizer evaluation metrics and report rows."""

import pytest

from llm101.tokenizer import (
    BPETokenizer,
    build_report,
    compression_ratio,
    token_count,
    unknown_count,
)

TEXTS = ["low", "lower", "lowest"]


@pytest.fixture()
def tokenizer() -> BPETokenizer:
    return BPETokenizer.train(TEXTS, 12)


def test_token_count_excludes_specials(tokenizer: BPETokenizer) -> None:
    assert token_count(tokenizer, "lower") == 3
    assert token_count(tokenizer, "lower") == len(tokenizer.encode("lower"))


def test_compression_ratio_hand_example(tokenizer: BPETokenizer) -> None:
    assert compression_ratio(tokenizer, "low") == 3.0
    assert compression_ratio(tokenizer, "lower") == pytest.approx(5 / 3)


def test_unknown_count(tokenizer: BPETokenizer) -> None:
    assert unknown_count(tokenizer, "low") == 0
    assert unknown_count(tokenizer, "lowx") == 1


def test_compression_ratio_rejects_empty_text(tokenizer: BPETokenizer) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        compression_ratio(tokenizer, "")


def test_report_rows_match_encode(tokenizer: BPETokenizer) -> None:
    rows = build_report(
        tokenizer,
        [("low", "low"), ("lower", "lower"), ("unknown", "lowx")],
    )

    assert [(row.label, row.chars, row.tokens, row.unknowns) for row in rows] == [
        ("low", 3, 1, 0),
        ("lower", 5, 3, 0),
        ("unknown", 4, 2, 1),
    ]
    assert rows[0].ratio == 3.0
    assert rows[1].ratio == pytest.approx(5 / 3)
    texts = ["low", "lower", "lowx"]
    assert all(
        row.tokens == len(tokenizer.encode(text))
        for row, text in zip(rows, texts)
    )
