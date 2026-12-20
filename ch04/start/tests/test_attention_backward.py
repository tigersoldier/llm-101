"""Red test for section 4.1: attention backward helpers are not implemented yet."""

from __future__ import annotations

import torch

from llm101.attention import attention_context_backward


def test_attention_context_backward_matches_finite_differences() -> None:
    """TODO 4.1/4.2: dA, dV, and dS match float64 central differences."""
    generator = torch.Generator().manual_seed(11)
    scores = torch.randn(2, 2, 3, 3, generator=generator, dtype=torch.float64)
    values = torch.randn(2, 2, 3, 4, generator=generator, dtype=torch.float64)
    grad_context = torch.randn(2, 2, 3, 4, generator=generator, dtype=torch.float64)
    weights = torch.softmax(scores, dim=-1)

    grad_weights, grad_values, grad_scores = attention_context_backward(
        weights, values, grad_context
    )

    assert grad_weights.shape == weights.shape
    assert grad_values.shape == values.shape
    assert grad_scores.shape == weights.shape
