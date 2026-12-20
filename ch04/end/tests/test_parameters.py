"""Tests for the section 3.3 Parameter container."""

from __future__ import annotations

import pytest
import torch

from llm101.layers import Embedding, LayerNorm, Linear
from llm101.parameters import Parameter


def test_parameter_initializes_value_and_grad() -> None:
    value = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    parameter = Parameter(value)

    assert parameter.value.shape == value.shape
    assert parameter.grad.shape == value.shape
    assert torch.count_nonzero(parameter.grad) == 0
    assert parameter.numel() == 4


def test_parameter_clones_value() -> None:
    value = torch.tensor([[1.0, 2.0]])
    parameter = Parameter(value)
    value[0, 0] = 99.0

    assert parameter.value[0, 0].item() == 1.0


def test_parameter_rejects_non_tensor_and_integer() -> None:
    with pytest.raises(TypeError, match="torch.Tensor"):
        Parameter([[1.0, 2.0]])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="floating-point"):
        Parameter(torch.tensor([1, 2]))


def test_parameter_rejects_autograd() -> None:
    value = torch.tensor([1.0], requires_grad=True)

    with pytest.raises(ValueError, match="autograd"):
        Parameter(value)


def test_grad_accumulates_two_contributions() -> None:
    parameter = Parameter(torch.zeros(2, 3))
    parameter.grad += torch.ones(2, 3)
    parameter.grad += torch.full((2, 3), 2.0)

    assert torch.equal(parameter.grad, torch.full((2, 3), 3.0))


def test_zero_grad_clears_in_place() -> None:
    parameter = Parameter(torch.ones(2, 2))
    parameter.grad += 1.0
    same_tensor = parameter.grad

    parameter.zero_grad()

    assert parameter.grad is same_tensor
    assert torch.count_nonzero(parameter.grad) == 0


def test_parameters_return_parameter_objects() -> None:
    linear = Linear(2, 3, generator=torch.Generator().manual_seed(0))
    embedding = Embedding(5, 2, generator=torch.Generator().manual_seed(1))
    layer_norm = LayerNorm(2)

    for layer in (linear, embedding, layer_norm):
        assert all(isinstance(parameter, Parameter) for parameter in layer.parameters())
    assert linear.weight.numel() + linear.bias.numel() == 9
    assert embedding.weight.numel() == 10
