"""Print the section 4.1 attention backward example and gradient checks."""

from __future__ import annotations

import torch
from llm101.gradcheck import finite_difference, relative_error

from llm101.attention import (
    MultiHeadSelfAttention,
    attention_context_backward,
    softmax_backward,
)


def _row(values: list[float]) -> str:
    return "[" + ", ".join(f"{value:.4f}" for value in values) + "]"


def _max_error(analytic: torch.Tensor, numeric: torch.Tensor) -> str:
    return f"{float(relative_error(analytic, numeric).max().item()):.3e}"


def main() -> None:
    print("fixed attention sample: d_model=8, n_heads=2, head_dim=4, B=2, T=3")
    attention = MultiHeadSelfAttention(
        8,
        2,
        generator=torch.Generator().manual_seed(3),
        dtype=torch.float64,
    )
    inputs = torch.randn(
        2,
        3,
        8,
        generator=torch.Generator().manual_seed(4),
        dtype=torch.float64,
    )
    _, cache = attention.forward(inputs)
    weights = cache["weights"]
    values = cache["v"]
    print(f"weights shape: {tuple(weights.shape)}")
    print(f"values shape: {tuple(values.shape)}")

    print("\nA = weights[0, 0]")
    for row in weights[0, 0].tolist():
        print(f"  {_row(row)}")
    upper = torch.triu(torch.ones(3, 3, dtype=torch.bool), diagonal=1)
    print(f"row sums: {weights[0, 0].sum(dim=-1).tolist()}")
    print(f"strict upper triangle zeros: {bool(torch.all(weights[0, 0][upper] == 0))}")

    grad_context = torch.zeros_like(values)
    grad_context[0, 0, 1] = torch.tensor(
        [1.0, -1.0, 0.5, 2.0],
        dtype=torch.float64,
    )
    grad_weights, grad_values, grad_scores_from_attention = (
        attention_context_backward(weights, values, grad_context)
    )
    print("\nhand-check row: batch 0, head 0, query position t=1")
    print(f"A[0,0,1]   = {_row(weights[0, 0, 1].tolist())}")
    print(f"dA[0,0,1]  = {_row(grad_weights[0, 0, 1].tolist())}")
    row_dot = float((grad_weights[0, 0, 1] * weights[0, 0, 1]).sum().item())
    print(f"rowsum(dA*A) = {row_dot:.6f}")
    print(f"dS[0,0,1]  = {_row(grad_scores_from_attention[0, 0, 1].tolist())}")
    print(
        "sum(dS[0,0,1]) = "
        f"{float(grad_scores_from_attention[0, 0, 1].sum().item()):.3e}"
    )
    print(f"dV[0,0,2]  = {_row(grad_values[0, 0, 2].tolist())}")

    print("\nfinite-difference checks: dA, dV")
    full_grad = torch.randn(
        2, 2, 3, 4, generator=torch.Generator().manual_seed(5), dtype=torch.float64
    )
    analytic_weights, analytic_values, _ = attention_context_backward(
        weights, values, full_grad
    )

    def context_loss() -> torch.Tensor:
        return ((weights @ values) * full_grad).sum()

    numeric_weights = finite_difference(weights, context_loss)
    numeric_values = finite_difference(values, context_loss)
    print(f"max relative error dA: {_max_error(analytic_weights, numeric_weights)}")
    print(f"max relative error dV: {_max_error(analytic_values, numeric_values)}")

    print("\nfinite-difference check: dS on finite scores")
    scores = torch.randn(
        2, 2, 3, 3, generator=torch.Generator().manual_seed(11), dtype=torch.float64
    )
    test_values = torch.randn(
        2, 2, 3, 4, generator=torch.Generator().manual_seed(12), dtype=torch.float64
    )
    test_grad = torch.randn(
        2, 2, 3, 4, generator=torch.Generator().manual_seed(13), dtype=torch.float64
    )
    test_weights = torch.softmax(scores, dim=-1)
    _, _, analytic_scores = attention_context_backward(
        test_weights, test_values, test_grad
    )

    def scores_loss() -> torch.Tensor:
        weights_now = torch.softmax(scores, dim=-1)
        return ((weights_now @ test_values) * test_grad).sum()

    numeric_scores = finite_difference(scores, scores_loss)
    print(f"max relative error dS: {_max_error(analytic_scores, numeric_scores)}")

    print("\nrow sum check for softmax_backward")
    raw = torch.randn(
        2, 2, 3, 3, generator=torch.Generator().manual_seed(6), dtype=torch.float64
    )
    softmax_weights = torch.softmax(raw, dim=-1)
    grad_weights = torch.randn(
        softmax_weights.shape,
        generator=torch.Generator().manual_seed(7),
        dtype=torch.float64,
    )
    grad_scores = softmax_backward(softmax_weights, grad_weights)
    print(
        "max |row sum(dS)|: "
        f"{float(grad_scores.sum(dim=-1).abs().max().item()):.3e}"
    )
    print(
        "masked dS max abs: "
        f"{float(grad_scores_from_attention[..., upper].abs().max().item()):.3e}"
    )


if __name__ == "__main__":
    main()
