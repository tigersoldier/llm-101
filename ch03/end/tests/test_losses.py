"""Tests for stable softmax and cross entropy (section 3.7)."""

from __future__ import annotations

import math

import pytest
import torch

from llm101.gradcheck import finite_difference, relative_error
from llm101.losses import softmax, softmax_cross_entropy
from llm101.stage2 import mean_cross_entropy


def test_softmax_matches_hand_example() -> None:
    """softmax([2, 1, 0]) is the three probabilities computed in the text."""
    logits = torch.tensor([[2.0, 1.0, 0.0]], dtype=torch.float64)

    probabilities = softmax(logits)

    torch.testing.assert_close(
        probabilities,
        torch.tensor([[0.66524096, 0.24472847, 0.09003057]], dtype=torch.float64),
        atol=1e-8,
        rtol=1e-8,
    )
    torch.testing.assert_close(
        probabilities.sum(dim=-1), torch.ones(1, dtype=torch.float64)
    )


def test_softmax_is_stable_for_large_logits() -> None:
    """Subtracting the row maximum keeps [1000,1001,1002] finite and unchanged."""
    shifted = torch.tensor([[-2.0, -1.0, 0.0]], dtype=torch.float64)
    large = torch.tensor([[1000.0, 1001.0, 1002.0]], dtype=torch.float64)

    shifted_probabilities = softmax(shifted)
    large_probabilities = softmax(large)

    assert torch.isfinite(large_probabilities).all()
    torch.testing.assert_close(large_probabilities, shifted_probabilities)


def test_cross_entropy_values() -> None:
    """Target 0 gives 0.4076; target 2 gives 2.4076 for [2,1,0]."""
    logits = torch.tensor([[2.0, 1.0, 0.0]], dtype=torch.float64)

    loss0, _ = softmax_cross_entropy(logits, torch.tensor([0]))
    loss2, _ = softmax_cross_entropy(logits, torch.tensor([2]))

    assert float(loss0.item()) == pytest.approx(0.40760596, abs=1e-8)
    assert float(loss2.item()) == pytest.approx(2.40760596, abs=1e-8)
    assert float(torch.exp(loss0).item()) == pytest.approx(
        math.exp(0.40760596), abs=1e-7
    )


def test_cross_entropy_gradient_matches_finite_differences() -> None:
    """dlogits equals a float64 central difference."""
    logits = torch.tensor([[2.0, 1.0, 0.0]], dtype=torch.float64)
    targets = torch.tensor([0])
    _loss, gradient = softmax_cross_entropy(logits, targets)

    def projected_loss() -> torch.Tensor:
        return softmax_cross_entropy(logits, targets)[0]

    numerical = finite_difference(logits, projected_loss)
    torch.testing.assert_close(gradient, numerical, atol=1e-8, rtol=1e-6)
    assert float(relative_error(gradient, numerical).max().item()) < 1e-6
    torch.testing.assert_close(
        gradient.sum(dim=-1), torch.zeros(1, dtype=torch.float64), atol=1e-10, rtol=0
    )


def test_cross_entropy_mean_over_positions() -> None:
    """Two positions average their losses and gradients."""
    logits = torch.tensor([[2.0, 1.0, 0.0], [0.0, 1.0, 2.0]], dtype=torch.float64)
    targets = torch.tensor([0, 2])
    loss, gradient = softmax_cross_entropy(logits, targets)

    first, first_gradient = softmax_cross_entropy(logits[0], targets[0])
    second, second_gradient = softmax_cross_entropy(logits[1], targets[1])
    expected_loss = (first + second) / 2
    expected_gradient = torch.stack((first_gradient, second_gradient)) / 2

    torch.testing.assert_close(loss, expected_loss)
    torch.testing.assert_close(gradient, expected_gradient)
    assert gradient.shape == logits.shape


def test_cross_entropy_rejects_bad_shapes_and_targets() -> None:
    """Shape, dtype, bounds and empty targets are validated."""
    logits = torch.zeros(2, 3, dtype=torch.float64)
    with pytest.raises(ValueError, match="targets shape"):
        softmax_cross_entropy(logits, torch.zeros(2, 1, dtype=torch.long))
    with pytest.raises(TypeError, match="torch.long"):
        softmax_cross_entropy(logits, torch.zeros(2, dtype=torch.float64))
    with pytest.raises(IndexError, match="vocabulary"):
        softmax_cross_entropy(logits, torch.tensor([0, 3]))
    with pytest.raises(ValueError, match="not be empty"):
        softmax_cross_entropy(torch.zeros(0, 3), torch.zeros(0, dtype=torch.long))
    with pytest.raises(TypeError, match="floating-point"):
        softmax_cross_entropy(
            torch.zeros(2, 3, dtype=torch.long), torch.zeros(2, dtype=torch.long)
        )


def test_stable_ce_matches_temporary_ce() -> None:
    """The stable implementation agrees with the chapter's temporary CE."""
    logits = torch.tensor([[2.0, 1.0, 0.0], [0.0, 1.0, 2.0]], dtype=torch.float64)
    targets = torch.tensor([0, 2])
    stable_loss, stable_gradient = softmax_cross_entropy(logits, targets)
    temporary_loss, temporary_gradient = mean_cross_entropy(logits, targets)

    torch.testing.assert_close(stable_loss, temporary_loss, atol=1e-10, rtol=0)
    torch.testing.assert_close(stable_gradient, temporary_gradient, atol=1e-10, rtol=0)


def test_next_token_shift_uses_adjacent_pairs() -> None:
    """The English and Chinese examples shift by one position."""
    english = [1, 366, 185, 186, 21, 2]
    chinese = [1, 365, 184, 207, 2]

    assert english[:-1] == [1, 366, 185, 186, 21]
    assert english[1:] == [366, 185, 186, 21, 2]
    assert chinese[:-1] == [1, 365, 184, 207]
    assert chinese[1:] == [365, 184, 207, 2]
