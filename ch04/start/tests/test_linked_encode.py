"""The linked-list encoder must match the reference scan encoder."""

from __future__ import annotations

import random
from pathlib import Path

import pytest
from llm101.baseline import CHINESE_SAMPLE, ENGLISH_SAMPLE

from llm101.tokenizer import BPETokenizer

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "samples"


def _load_training_texts() -> list[str]:
    texts: list[str] = []
    for name in ("english.txt", "chinese.txt"):
        texts.extend((SAMPLES_DIR / name).read_text(encoding="utf-8").splitlines())
    return texts


@pytest.fixture(scope="module")
def tokenizer() -> BPETokenizer:
    return BPETokenizer.train(_load_training_texts(), 512, min_frequency=2)


def test_linked_encode_matches_naive_on_fixed_samples(
    tokenizer: BPETokenizer,
) -> None:
    for text in (ENGLISH_SAMPLE, CHINESE_SAMPLE, "猫🦊", ""):
        assert tokenizer.encode(text) == tokenizer.encode_naive(text)
        assert tokenizer.encode(text, add_bos=True, add_eos=True) == (
            tokenizer.encode_naive(text, add_bos=True, add_eos=True)
        )


def test_linked_encode_matches_naive_on_random_strings(
    tokenizer: BPETokenizer,
) -> None:
    random.seed(0)
    alphabet = "abcde fghij中文🦊"
    for _ in range(200):
        text = "".join(random.choice(alphabet) for _ in range(random.randrange(60)))
        assert tokenizer.encode(text) == tokenizer.encode_naive(text)


def test_linked_encode_matches_naive_on_toy_overlaps() -> None:
    tokenizer = BPETokenizer(
        ("a", "b", "c", "d"),
        (
            ("a", "b"),
            ("b", "c"),
            ("ab", "c"),
            ("c", "a"),
            ("d", "a"),
        ),
    )
    for text in ("abcd", "abc", "abcabc", "acb", "bbb"):
        assert tokenizer.encode(text) == tokenizer.encode_naive(text)
    assert tokenizer.encode("abcd") == [
        tokenizer.vocabulary.index("abc"),
        tokenizer.vocabulary.index("d"),
    ]


def test_linked_encode_matches_naive_for_long_text(tokenizer: BPETokenizer) -> None:
    text = "the cat sat on the mat 小猫坐在垫子上 " * 100
    assert tokenizer.encode(text) == tokenizer.encode_naive(text)


def test_linked_encode_keeps_unknown_code_points_separate(
    tokenizer: BPETokenizer,
) -> None:
    assert tokenizer.encode("猫🦊") == [104, 0]
    assert tokenizer.encode("🦊猫") == [0, 104]
    assert tokenizer.encode("a🦊b") == tokenizer.encode_naive("a🦊b")
