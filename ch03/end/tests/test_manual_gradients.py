"""Finite-difference checks for sections 3.2-3.4."""

from __future__ import annotations

import math

import pytest
import torch

from llm101.gradcheck import finite_difference, relative_error
from llm101.layers import GELU, Embedding, LayerNorm, Linear
from llm101.losses import softmax_cross_entropy
from llm101.next_token import pair_tensors
from llm101.stage2 import ToyStack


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


def test_linear_backward_matches_finite_differences() -> None:
    """Layer gradients match a float64 central difference."""
    layer = Linear(
        2, 3, generator=torch.Generator().manual_seed(0), dtype=torch.float64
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
    numerical_weight = finite_difference(layer.weight.value, projected_loss)
    numerical_bias = finite_difference(layer.bias.value, projected_loss)

    torch.testing.assert_close(grad_input, numerical_input, atol=1e-8, rtol=1e-6)
    torch.testing.assert_close(
        layer.weight.grad, numerical_weight, atol=1e-8, rtol=1e-6
    )
    torch.testing.assert_close(layer.bias.grad, numerical_bias, atol=1e-8, rtol=1e-6)


def test_linear_backward_flattens_leading_dims() -> None:
    """A [2, 3, 4] input returns dX in the same shape and dW/db in weight shapes."""
    layer = Linear(
        4, 5, generator=torch.Generator().manual_seed(1), dtype=torch.float64
    )
    inputs = torch.randn(
        2, 3, 4, generator=torch.Generator().manual_seed(2), dtype=torch.float64
    )
    grad_output = torch.randn(
        2, 3, 5, generator=torch.Generator().manual_seed(3), dtype=torch.float64
    )

    layer.forward(inputs)
    grad_input = layer.backward(grad_output)

    assert grad_input.shape == inputs.shape
    assert layer.weight.grad.shape == layer.weight.value.shape
    assert layer.bias.grad.shape == layer.bias.value.shape


def test_linear_backward_accumulates_and_clears() -> None:
    """Two backward calls accumulate; zero_grad resets the buffer."""
    layer = Linear(
        2, 3, generator=torch.Generator().manual_seed(0), dtype=torch.float64
    )
    inputs = torch.tensor([[0.2, -0.4], [0.7, 0.3]], dtype=torch.float64)
    grad_output = torch.tensor(
        [[0.1, -0.2, 0.5], [0.4, 0.3, -0.1]], dtype=torch.float64
    )

    layer.forward(inputs)
    first = layer.backward(grad_output).clone()
    first_weight = layer.weight.grad.clone()
    layer.forward(inputs)
    second = layer.backward(grad_output)

    torch.testing.assert_close(second, first)
    torch.testing.assert_close(layer.weight.grad, first_weight * 2)
    layer.weight.zero_grad()
    layer.bias.zero_grad()
    assert torch.count_nonzero(layer.weight.grad) == 0
    assert torch.count_nonzero(layer.bias.grad) == 0


def test_linear_backward_requires_forward_and_checks_shape() -> None:
    """Backward needs a cache and a gradient with the output shape."""
    layer = Linear(2, 3)
    with pytest.raises(RuntimeError, match="forward"):
        layer.backward(torch.zeros(2, 3))

    layer.forward(torch.zeros(2, 2))
    with pytest.raises(ValueError, match="grad_output"):
        layer.backward(torch.zeros(2, 2))


def test_embedding_backward_accumulates_repeated_ids() -> None:
    """Repeated id 1 receives the sum of both positions; unused rows stay zero."""
    embedding = Embedding(
        5, 2, generator=torch.Generator().manual_seed(1), dtype=torch.float64
    )
    indices = torch.tensor([[1, 2, 1]], dtype=torch.long)
    grad_output = torch.tensor(
        [[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]], dtype=torch.float64
    )

    embedding.forward(indices)
    assert embedding.backward(grad_output) is None

    expected = torch.zeros(5, 2, dtype=torch.float64)
    expected[1] = torch.tensor([6.0, 8.0], dtype=torch.float64)
    expected[2] = torch.tensor([3.0, 4.0], dtype=torch.float64)
    torch.testing.assert_close(embedding.weight.grad, expected)


def test_embedding_backward_matches_finite_differences() -> None:
    """The scatter-add result matches a float64 central difference."""
    embedding = Embedding(
        5, 2, generator=torch.Generator().manual_seed(1), dtype=torch.float64
    )
    indices = torch.tensor([1, 2, 1], dtype=torch.long)
    grad_output = torch.tensor(
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.float64
    )

    embedding.forward(indices)
    embedding.backward(grad_output)

    def projected_loss() -> torch.Tensor:
        return (embedding.forward(indices) * grad_output).sum()

    numerical = finite_difference(embedding.weight.value, projected_loss)
    torch.testing.assert_close(embedding.weight.grad, numerical, atol=1e-8, rtol=1e-6)


def test_embedding_backward_requires_forward_and_checks_shape() -> None:
    """Backward needs cached indices and the output shape."""
    embedding = Embedding(5, 2)
    with pytest.raises(RuntimeError, match="forward"):
        embedding.backward(torch.zeros(1, 2))

    embedding.forward(torch.tensor([1, 2], dtype=torch.long))
    with pytest.raises(ValueError, match="grad_output"):
        embedding.backward(torch.zeros(2, 3))


def test_layer_norm_backward_matches_finite_differences() -> None:
    """LayerNorm dX/dgain/dbias match a float64 central difference."""
    layer = LayerNorm(3, dtype=torch.float64)
    layer.gain.value = torch.tensor([2.0, 1.0, 0.5], dtype=torch.float64)
    layer.bias.value = torch.tensor([0.1, -0.2, 0.3], dtype=torch.float64)
    inputs = torch.tensor([[0.2, -0.4, 0.7]], dtype=torch.float64)
    grad_output = torch.tensor([[0.4, -0.2, 0.3]], dtype=torch.float64)

    layer.forward(inputs)
    grad_input = layer.backward(grad_output)

    def projected_loss() -> torch.Tensor:
        return (layer.forward(inputs) * grad_output).sum()

    numerical_input = finite_difference(inputs, projected_loss)
    numerical_gain = finite_difference(layer.gain.value, projected_loss)
    numerical_bias = finite_difference(layer.bias.value, projected_loss)

    torch.testing.assert_close(grad_input, numerical_input, atol=1e-7, rtol=1e-5)
    torch.testing.assert_close(layer.gain.grad, numerical_gain, atol=1e-7, rtol=1e-5)
    torch.testing.assert_close(layer.bias.grad, numerical_bias, atol=1e-7, rtol=1e-5)


def test_layer_norm_naive_gradient_fails() -> None:
    """The elementwise scaling without the mean/variance corrections is wrong."""
    layer = LayerNorm(3, dtype=torch.float64)
    layer.gain.value = torch.tensor([2.0, 1.0, 0.5], dtype=torch.float64)
    inputs = torch.tensor([[0.2, -0.4, 0.7]], dtype=torch.float64)
    grad_output = torch.tensor([[0.4, -0.2, 0.3]], dtype=torch.float64)

    layer.forward(inputs)
    grad_input = layer.backward(grad_output)

    def projected_loss() -> torch.Tensor:
        return (layer.forward(inputs) * grad_output).sum()

    numerical = finite_difference(inputs, projected_loss)
    inverse_std = torch.rsqrt(
        inputs.var(dim=-1, unbiased=False, keepdim=True) + layer.eps
    )
    naive = grad_output * layer.gain.value * inverse_std
    error = float(relative_error(naive, numerical).max().item())
    assert error > 1e-2
    assert not torch.allclose(naive, grad_input)


def test_layer_norm_gradient_is_zero_sum() -> None:
    """The corrected dX has no component along the constant/mean direction."""
    layer = LayerNorm(4, dtype=torch.float64)
    inputs = torch.tensor([[0.2, -0.4, 0.7, 1.1]], dtype=torch.float64)
    grad_output = torch.tensor([[0.4, -0.2, 0.3, 0.5]], dtype=torch.float64)

    layer.forward(inputs)
    grad_input = layer.backward(grad_output)

    torch.testing.assert_close(
        grad_input.sum(dim=-1), torch.zeros(1, dtype=torch.float64), atol=1e-10, rtol=0
    )


def test_layer_norm_gain_bias_reduce_leading_dims() -> None:
    """A [2,3,4] input gives dX [2,3,4] and dgain/dbias [4]."""
    layer = LayerNorm(4, dtype=torch.float64)
    inputs = torch.randn(
        2, 3, 4, generator=torch.Generator().manual_seed(5), dtype=torch.float64
    )
    grad_output = torch.randn(
        2, 3, 4, generator=torch.Generator().manual_seed(6), dtype=torch.float64
    )

    layer.forward(inputs)
    grad_input = layer.backward(grad_output)

    assert grad_input.shape == (2, 3, 4)
    assert layer.gain.grad.shape == (4,)
    assert layer.bias.grad.shape == (4,)
    torch.testing.assert_close(layer.bias.grad, grad_output.reshape(-1, 4).sum(dim=0))


def test_layer_norm_constant_input_is_finite() -> None:
    """eps keeps the normalized value and gradient finite for zero variance."""
    layer = LayerNorm(4, dtype=torch.float64)
    inputs = torch.ones(2, 4, dtype=torch.float64)
    grad_output = torch.ones(1, 4, dtype=torch.float64)

    outputs = layer.forward(inputs)
    grad_input = layer.backward(grad_output.expand(2, 4))

    torch.testing.assert_close(outputs, torch.zeros(2, 4, dtype=torch.float64))
    assert torch.isfinite(grad_input).all()
    assert torch.isfinite(layer.gain.grad).all()


def test_layer_norm_backward_requires_forward_and_checks_shape() -> None:
    """Backward needs cached statistics and the input shape."""
    layer = LayerNorm(4)
    with pytest.raises(RuntimeError, match="forward"):
        layer.backward(torch.zeros(1, 4))

    layer.forward(torch.zeros(1, 4))
    with pytest.raises(ValueError, match="grad_output"):
        layer.backward(torch.zeros(1, 3))


def test_gelu_exact_matches_reference() -> None:
    """The exact erf formula matches a float64 reference."""
    gelu = GELU()
    inputs = torch.tensor([-1.0, 0.0, 1.0, 2.0], dtype=torch.float64)
    expected = (
        0.5
        * inputs
        * (1.0 + torch.erf(inputs / torch.sqrt(torch.tensor(2.0, dtype=torch.float64))))
    )

    torch.testing.assert_close(gelu.forward(inputs), expected, atol=1e-12, rtol=0)


def test_gelu_backward_matches_finite_differences() -> None:
    """The exact GELU derivative matches a float64 central difference."""
    gelu = GELU()
    inputs = torch.tensor([[-1.5, -0.2, 0.7, 1.4]], dtype=torch.float64)
    grad_output = torch.tensor([[0.3, -0.4, 0.8, 0.2]], dtype=torch.float64)

    gelu.forward(inputs)
    grad_input = gelu.backward(grad_output)

    def projected_loss() -> torch.Tensor:
        return (gelu.forward(inputs) * grad_output).sum()

    numerical = finite_difference(inputs, projected_loss)
    torch.testing.assert_close(grad_input, numerical, atol=1e-8, rtol=1e-6)


def test_gelu_tanh_difference_below_bound() -> None:
    """The old tanh approximation differs from exact GELU by less than 2e-3."""
    inputs = torch.tensor([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0], dtype=torch.float64)
    exact = GELU().forward(inputs)
    tanh = (
        0.5
        * inputs
        * (
            1.0
            + torch.tanh(math.sqrt(2.0 / math.pi) * (inputs + 0.044715 * inputs.pow(3)))
        )
    )

    difference = (exact - tanh).abs().max()
    assert float(difference.item()) < 2e-3


def test_gelu_backward_requires_forward_and_checks_shape() -> None:
    """Backward needs the cached input and the same shape as the output."""
    gelu = GELU()
    with pytest.raises(RuntimeError, match="forward"):
        gelu.backward(torch.zeros(2))

    gelu.forward(torch.zeros(2))
    with pytest.raises(ValueError, match="grad_output"):
        gelu.backward(torch.zeros(3))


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


def test_toy_stack_sampled_gradients_match_finite_differences() -> None:
    """The full LN+GELU stack's sampled gradients match float64 differences."""
    model = ToyStack(
        seed=7,
        use_layer_norm=True,
        use_gelu=True,
        dtype=torch.float64,
    )
    inputs, targets = pair_tensors()

    def loss_value() -> torch.Tensor:
        loss, _ = softmax_cross_entropy(model.forward(inputs), targets)
        return loss

    for parameter in model.parameters():
        parameter.zero_grad()
    _, grad_logits = softmax_cross_entropy(model.forward(inputs), targets)
    grad_hidden = model.output.backward(grad_logits)
    assert model.gelu is not None
    grad_hidden = model.gelu.backward(grad_hidden)
    grad_embedded = model.hidden.backward(grad_hidden)
    assert model.norm is not None
    grad_embedded = model.norm.backward(grad_embedded)
    model.embedding.backward(grad_embedded)

    samples = (
        ("embedding", model.embedding.weight, 366 * model.embedding.embedding_dim),
        ("norm gain", model.norm.gain, 0),
        ("norm bias", model.norm.bias, 0),
        ("hidden weight", model.hidden.weight, 0),
        ("hidden bias", model.hidden.bias, 0),
        ("output weight", model.output.weight, 0),
        ("output bias", model.output.bias, 0),
    )
    errors: list[float] = []
    for _, parameter, index in samples:
        element = parameter.value.reshape(-1)[index : index + 1]
        numerical = finite_difference(element, loss_value)
        analytical = parameter.grad.reshape(-1)[index : index + 1]
        errors.append(float(relative_error(analytical, numerical).max().item()))

    assert max(errors) < 1e-5
