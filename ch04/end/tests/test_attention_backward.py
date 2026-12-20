"""Finite-difference and mask checks for section 4.1 attention backward."""

from __future__ import annotations

import pytest
import torch
from llm101.gradcheck import finite_difference

from llm101.attention import (
    MultiHeadSelfAttention,
    attention_context_backward,
    softmax_backward,
)


def _small_case() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(11)
    scores = torch.randn(2, 2, 3, 3, generator=generator, dtype=torch.float64)
    values = torch.randn(2, 2, 3, 4, generator=generator, dtype=torch.float64)
    grad_context = torch.randn(2, 2, 3, 4, generator=generator, dtype=torch.float64)
    return scores, values, grad_context


def test_dA_dV_dS_match_finite_differences() -> None:
    """dA, dV, and dS match float64 central differences."""
    scores, values, grad_context = _small_case()
    weights = torch.softmax(scores, dim=-1)

    grad_weights, grad_values, grad_scores = attention_context_backward(
        weights, values, grad_context
    )

    def context_loss() -> torch.Tensor:
        return ((weights @ values) * grad_context).sum()

    numerical_weights = finite_difference(weights, context_loss)
    numerical_values = finite_difference(values, context_loss)

    def scores_loss() -> torch.Tensor:
        weights_now = torch.softmax(scores, dim=-1)
        return ((weights_now @ values) * grad_context).sum()

    numerical_scores = finite_difference(scores, scores_loss)

    torch.testing.assert_close(
        grad_weights, numerical_weights, atol=1e-8, rtol=1e-6
    )
    torch.testing.assert_close(grad_values, numerical_values, atol=1e-8, rtol=1e-6)
    torch.testing.assert_close(grad_scores, numerical_scores, atol=1e-8, rtol=1e-6)


def test_causal_mask_has_zero_gradient() -> None:
    """Causal mask keeps the strict upper triangle at zero in dS."""
    attention = MultiHeadSelfAttention(
        8,
        2,
        generator=torch.Generator().manual_seed(3),
        dtype=torch.float64,
    )
    inputs = torch.randn(
        2, 3, 8, generator=torch.Generator().manual_seed(4), dtype=torch.float64
    )
    _, cache = attention.forward(inputs)
    weights = cache["weights"]
    values = cache["v"]
    grad_context = torch.randn(
        2, 2, 3, 4, generator=torch.Generator().manual_seed(5), dtype=torch.float64
    )

    grad_weights, grad_values, grad_scores = attention_context_backward(
        weights, values, grad_context
    )

    upper = torch.triu(torch.ones(3, 3, dtype=torch.bool), diagonal=1)
    assert torch.all(weights[..., upper] == 0)
    assert torch.all(grad_scores[..., upper] == 0)
    assert grad_weights.shape == weights.shape
    assert grad_values.shape == values.shape
    assert grad_scores.shape == weights.shape


def test_softmax_row_sum_is_zero() -> None:
    """Every row of a softmax backward gradient sums to zero."""
    scores = torch.randn(
        2, 2, 3, 3, generator=torch.Generator().manual_seed(6), dtype=torch.float64
    )
    weights = torch.softmax(scores, dim=-1)
    grad_weights = torch.randn(
        weights.shape,
        generator=torch.Generator().manual_seed(14),
        dtype=torch.float64,
    )

    grad_scores = softmax_backward(weights, grad_weights)

    torch.testing.assert_close(
        grad_scores.sum(dim=-1),
        torch.zeros(2, 2, 3, dtype=torch.float64),
        atol=1e-12,
        rtol=0,
    )


def test_attention_context_backward_supports_single_sequence_shape() -> None:
    """The helper also accepts an unbatched [H, T, D] context."""
    generator = torch.Generator().manual_seed(7)
    weights = torch.softmax(
        torch.randn(2, 3, 3, generator=generator, dtype=torch.float64), dim=-1
    )
    values = torch.randn(2, 3, 4, generator=generator, dtype=torch.float64)
    grad_context = torch.randn(2, 3, 4, generator=generator, dtype=torch.float64)

    grad_weights, grad_values, grad_scores = attention_context_backward(
        weights, values, grad_context
    )

    assert grad_weights.shape == (2, 3, 3)
    assert grad_values.shape == (2, 3, 4)
    assert grad_scores.shape == (2, 3, 3)


def test_attention_context_backward_checks_shapes() -> None:
    """Shape mismatches raise ValueError with the offending tensor name."""
    weights = torch.zeros(2, 3, 3, dtype=torch.float64)
    values = torch.zeros(2, 3, 4, dtype=torch.float64)
    grad_context = torch.zeros(2, 3, 4, dtype=torch.float64)

    with pytest.raises(ValueError, match="grad_context"):
        attention_context_backward(weights, values, torch.zeros(2, 3, 5))
    with pytest.raises(ValueError, match="weights"):
        attention_context_backward(torch.zeros(2, 2, 3), values, grad_context)
    with pytest.raises(ValueError, match="grad_weights"):
        softmax_backward(weights, torch.zeros(2, 3, 2))
    with pytest.raises(ValueError, match="at least one dimension"):
        softmax_backward(torch.tensor(1.0), torch.tensor(1.0))
    with pytest.raises(ValueError, match="at least two dimensions"):
        attention_context_backward(
            torch.zeros(3, 3), torch.zeros(3), torch.zeros(3)
        )
