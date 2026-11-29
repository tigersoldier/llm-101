"""Tests for the section 3.1 loss comparison."""

from __future__ import annotations

import math

import pytest
from llm101.loss_report import (
    RANDOM_SEED,
    UNIFORM_LOSS,
    average_loss,
    build_report,
)


def test_fixed_and_random_losses_match_the_report() -> None:
    """The two initialized models stay close to uniform guessing."""
    assert average_loss(7) == pytest.approx(6.247080, abs=1e-5)
    assert average_loss(RANDOM_SEED) == pytest.approx(6.226605, abs=1e-5)


def test_uniform_loss_is_log_vocab_size() -> None:
    """A uniform predictor over 512 tokens has loss ln(512)."""
    assert UNIFORM_LOSS == pytest.approx(math.log(512))
    assert UNIFORM_LOSS == pytest.approx(6.238325, abs=1e-5)


def test_report_rows_are_ordered_and_reproducible() -> None:
    """The report keeps the fixed, random, uniform order and repeats itself."""
    rows = build_report()

    assert [row.name for row in rows] == [
        "第 2 章固定权重（seed 7）",
        "另一组随机权重（seed 1）",
        "均匀预测（参照）",
    ]
    assert [row.seed for row in rows] == [7, 1, None]
    assert rows[2].loss == pytest.approx(UNIFORM_LOSS)
    assert [row.loss for row in build_report()] == pytest.approx(
        [row.loss for row in rows]
    )
