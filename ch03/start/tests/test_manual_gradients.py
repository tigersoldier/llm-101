"""Red tests for chapter 3: gradients are implemented section by section."""

from __future__ import annotations

import torch
from llm101.gradcheck import finite_difference

from llm101.layers import Embedding, Linear
from llm101.losses import softmax_cross_entropy
from llm101.parameters import Parameter


def _value(holder: torch.Tensor | Parameter) -> torch.Tensor:
    """Return the tensor for either a raw tensor or a chapter 3 Parameter."""
    return holder.value if isinstance(holder, Parameter) else holder


def test_parameter_records_gradient() -> None:
    """TODO 3.3: Parameter stores value/grad, clears grad, and counts elements."""
    parameter = Parameter(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))

    assert parameter.grad.shape == parameter.value.shape
    parameter.grad += 1.0
    parameter.zero_grad()
    assert torch.count_nonzero(parameter.grad) == 0
    assert parameter.numel() == 4


def test_linear_and_embedding_backwards_match_finite_differences() -> None:
    """TODO 3.4: Linear/Embedding backward return and accumulate exact gradients."""
    layer = Linear(
        2,
        3,
        generator=torch.Generator().manual_seed(0),
        dtype=torch.float64,
    )
    inputs = torch.tensor([[0.2, -0.4], [0.7, 0.3]], dtype=torch.float64)
    grad_output = torch.tensor(
        [[0.1, -0.2, 0.5], [0.4, 0.3, -0.1]], dtype=torch.float64
    )

    layer.forward(inputs)
    grad_input = layer.backward(grad_output)

    def projected_loss() -> torch.Tensor:
        return (layer.forward(inputs) * grad_output).sum()

    numerical_input = finite_difference(inputs, projected_loss)
    numerical_weight = finite_difference(_value(layer.weight), projected_loss)
    numerical_bias = finite_difference(_value(layer.bias), projected_loss)

    torch.testing.assert_close(grad_input, numerical_input, atol=1e-8, rtol=1e-6)
    torch.testing.assert_close(
        _value(layer.weight.grad), numerical_weight, atol=1e-8, rtol=1e-6
    )
    torch.testing.assert_close(
        _value(layer.bias.grad), numerical_bias, atol=1e-8, rtol=1e-6
    )

    embedding = Embedding(
        5,
        2,
        generator=torch.Generator().manual_seed(1),
        dtype=torch.float64,
    )
    indices = torch.tensor([[1, 2, 1]], dtype=torch.long)
    embedding_grad_output = torch.tensor(
        [[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]], dtype=torch.float64
    )

    embedding.forward(indices)
    embedding.backward(embedding_grad_output)

    def embedding_loss() -> torch.Tensor:
        return (embedding.forward(indices) * embedding_grad_output).sum()

    numerical_embedding = finite_difference(_value(embedding.weight), embedding_loss)
    torch.testing.assert_close(
        _value(embedding.weight.grad),
        numerical_embedding,
        atol=1e-8,
        rtol=1e-6,
    )


def test_softmax_cross_entropy_matches_hand_computation() -> None:
    """TODO 3.7: stable softmax cross entropy returns the hand-computed loss/gradient."""
    logits = torch.tensor([[2.0, 1.0, 0.0]], dtype=torch.float64)
    targets = torch.tensor([0], dtype=torch.long)

    loss, grad_logits = softmax_cross_entropy(logits, targets)

    torch.testing.assert_close(loss, torch.tensor(0.40760596, dtype=torch.float64))
    torch.testing.assert_close(
        grad_logits,
        torch.tensor([[-0.33475904, 0.24472847, 0.09003057]], dtype=torch.float64),
        atol=1e-8,
        rtol=1e-8,
    )
