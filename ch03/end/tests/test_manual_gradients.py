"""Finite-difference checks for section 3.2."""

from __future__ import annotations

import pytest
import torch
from llm101.gradcheck import finite_difference, relative_error


def test_finite_difference_matches_analytic() -> None:
    """The central difference of (2x+1)^2 at x=1 is 12."""
    x = torch.tensor(1.0, dtype=torch.float64)

    numerical = finite_difference(x, lambda: (2.0 * x + 1.0) ** 2, h=1e-6)

    torch.testing.assert_close(
        numerical, torch.tensor(12.0, dtype=torch.float64), atol=1e-8, rtol=0
    )


def test_finite_difference_step_size() -> None:
    """For a cubic, the error first falls then rises as h shrinks."""
    errors: list[float] = []
    for h in (1e-2, 1e-6, 1e-9):
        x = torch.tensor(1.0, dtype=torch.float64)
        numerical = finite_difference(x, lambda x=x: x**3, h=h)
        errors.append(abs(float(numerical.item()) - 3.0))

    assert errors[1] < errors[0]
    assert errors[1] < errors[2]


def test_finite_difference_tiny_linear() -> None:
    """The hand-computed Linear gradients match the numerical check."""
    x = torch.tensor([[0.2, -0.4], [0.7, 0.3]], dtype=torch.float64)
    weight = torch.tensor([[0.1, -0.2, 0.3], [0.4, 0.5, -0.6]], dtype=torch.float64)
    bias = torch.tensor([0.01, -0.02, 0.03], dtype=torch.float64)
    grad_output = torch.tensor(
        [[0.1, -0.2, 0.5], [0.4, 0.3, -0.1]], dtype=torch.float64
    )

    def projected_loss() -> torch.Tensor:
        output = x @ weight + bias
        return (output * grad_output).sum()

    numerical_weight = finite_difference(weight, projected_loss)
    numerical_bias = finite_difference(bias, projected_loss)
    numerical_input = finite_difference(x, projected_loss)

    torch.testing.assert_close(
        x.T @ grad_output, numerical_weight, atol=1e-9, rtol=1e-7
    )
    torch.testing.assert_close(
        grad_output.sum(dim=0), numerical_bias, atol=1e-9, rtol=1e-7
    )
    torch.testing.assert_close(
        grad_output @ weight.T, numerical_input, atol=1e-9, rtol=1e-7
    )


def test_relative_error_handles_zero() -> None:
    """Two zero gradients produce zero relative error, not a division error."""
    zero = torch.zeros(3, dtype=torch.float64)

    error = relative_error(zero, zero)

    torch.testing.assert_close(error, zero)


def test_finite_difference_rejects_bad_inputs() -> None:
    with pytest.raises(TypeError, match="floating-point"):
        finite_difference(torch.tensor([1, 2]), lambda: torch.tensor(0.0))
    with pytest.raises(ValueError, match="positive"):
        finite_difference(torch.tensor(1.0), lambda: torch.tensor(0.0), h=0.0)
