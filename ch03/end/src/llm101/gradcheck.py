"""Numerical gradient checks for the hand-written backward pass."""

from __future__ import annotations

from collections.abc import Callable
from itertools import product

import torch


def finite_difference(
    tensor: torch.Tensor,
    function: Callable[[], torch.Tensor],
    h: float = 1e-6,
) -> torch.Tensor:
    """Estimate the gradient of a scalar function by central differences.

    ``tensor`` is perturbed element by element in place; ``function`` is
    re-evaluated after each perturbation and must return a scalar tensor.
    The original values are restored before returning.
    """
    if not tensor.is_floating_point():
        raise TypeError("finite differences require a floating-point tensor")
    if h <= 0:
        raise ValueError("h must be positive")
    numerical = torch.empty_like(tensor)
    for index in product(*(range(size) for size in tensor.shape)):
        original = tensor[index].item()
        tensor[index] = original + h
        positive = function().item()
        tensor[index] = original - h
        negative = function().item()
        tensor[index] = original
        numerical[index] = (positive - negative) / (2.0 * h)
    return numerical


def relative_error(analytic: torch.Tensor, numeric: torch.Tensor) -> torch.Tensor:
    """Return elementwise relative error with a small zero-safe denominator."""
    if analytic.shape != numeric.shape:
        raise ValueError("analytic and numeric gradients must have the same shape")
    denominator = analytic.abs() + numeric.abs() + 1e-12
    return (analytic - numeric).abs() / denominator
