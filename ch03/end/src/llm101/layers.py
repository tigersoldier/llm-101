"""Building blocks with forward and backward passes (chapters 1 and 3)."""

from __future__ import annotations

import math

import torch

from llm101.parameters import Parameter


class Linear:
    """y = x W + b."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        generator: torch.Generator | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if in_features <= 0 or out_features <= 0:
            raise ValueError("linear dimensions must be positive")
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(
            torch.randn(in_features, out_features, generator=generator, dtype=dtype)
            * 0.02
        )
        self.bias = Parameter(torch.zeros(out_features, dtype=dtype))
        self._input: torch.Tensor | None = None

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.shape[-1] != self.in_features:
            raise ValueError("last dimension does not match in_features")
        self._input = inputs.clone()
        return inputs @ self.weight.value + self.bias.value

    def parameters(self) -> tuple[Parameter, ...]:
        """Return the weight and bias holders."""
        return (self.weight, self.bias)

    def backward(self, grad_output: torch.Tensor) -> torch.Tensor:
        """Return dX and accumulate dW/db into the Parameter buffers."""
        if self._input is None:
            raise RuntimeError("Linear.backward requires a preceding forward")
        inputs = self._input
        try:
            expected = (*inputs.shape[:-1], self.out_features)
            if grad_output.shape != expected:
                raise ValueError(
                    f"grad_output shape {tuple(grad_output.shape)} does not match "
                    f"expected {tuple(expected)}"
                )
            input_rows = inputs.reshape(-1, self.in_features)
            grad_rows = grad_output.reshape(-1, self.out_features)
            grad_weight = input_rows.T @ grad_rows
            grad_bias = grad_rows.sum(dim=0)
            grad_input = (grad_rows @ self.weight.value.T).reshape(inputs.shape)
            self.weight.grad.add_(grad_weight)
            self.bias.grad.add_(grad_bias)
            return grad_input
        finally:
            self._input = None


class Embedding:
    """Lookup table from token id to vector."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        generator: torch.Generator | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if num_embeddings <= 0 or embedding_dim <= 0:
            raise ValueError("embedding dimensions must be positive")
        initial = (
            torch.randn(num_embeddings, embedding_dim, generator=generator, dtype=dtype)
            * 0.02
        )
        self.weight = Parameter(initial)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self._indices: torch.Tensor | None = None

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        if token_ids.dtype != torch.long:
            raise TypeError("embedding indices must have dtype torch.long")
        if token_ids.numel() and (
            bool((token_ids < 0).any())
            or bool((token_ids >= self.num_embeddings).any())
        ):
            raise IndexError("embedding index is outside the vocabulary")
        self._indices = token_ids.clone()
        return self.weight.value[token_ids]

    def parameters(self) -> tuple[Parameter, ...]:
        """Return the embedding table holder."""
        return (self.weight,)

    def backward(self, grad_output: torch.Tensor) -> None:
        """Scatter-add dY into the rows selected by the cached token ids."""
        if self._indices is None:
            raise RuntimeError("Embedding.backward requires a preceding forward")
        indices = self._indices
        try:
            expected = (*indices.shape, self.embedding_dim)
            if grad_output.shape != expected:
                raise ValueError(
                    f"grad_output shape {tuple(grad_output.shape)} does not match "
                    f"expected {tuple(expected)}"
                )
            flat_indices = indices.reshape(-1)
            flat_grad = grad_output.reshape(-1, self.embedding_dim)
            self.weight.grad.index_add_(0, flat_indices, flat_grad)
        finally:
            self._indices = None


class LayerNorm:
    """Normalise the last dimension, then scale and shift."""

    def __init__(
        self,
        normalized_shape: int,
        *,
        eps: float = 1e-5,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if normalized_shape <= 0:
            raise ValueError("normalized_shape must be positive")
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.gain = Parameter(torch.ones(normalized_shape, dtype=dtype))
        self.bias = Parameter(torch.zeros(normalized_shape, dtype=dtype))
        self._normalized: torch.Tensor | None = None
        self._inverse_std: torch.Tensor | None = None
        self._input_shape: tuple[int, ...] | None = None

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.shape[-1] != self.normalized_shape:
            raise ValueError("last dimension does not match normalized_shape")
        mean = inputs.mean(dim=-1, keepdim=True)
        variance = inputs.var(dim=-1, unbiased=False, keepdim=True)
        inverse_std = torch.rsqrt(variance + self.eps)
        normalized = (inputs - mean) * inverse_std
        self._normalized = normalized.clone()
        self._inverse_std = inverse_std.clone()
        self._input_shape = tuple(inputs.shape)
        return normalized * self.gain.value + self.bias.value

    def parameters(self) -> tuple[Parameter, ...]:
        """Return the gain and bias holders."""
        return (self.gain, self.bias)

    def backward(self, grad_output: torch.Tensor) -> torch.Tensor:
        """Return dX and accumulate dgain/dbias over all leading positions."""
        if self._normalized is None or self._inverse_std is None:
            raise RuntimeError("LayerNorm.backward requires a preceding forward")
        normalized = self._normalized
        inverse_std = self._inverse_std
        input_shape = self._input_shape
        try:
            if grad_output.shape != input_shape:
                raise ValueError(
                    f"grad_output shape {tuple(grad_output.shape)} does not match "
                    f"expected {input_shape}"
                )
            rows = grad_output.reshape(-1, self.normalized_shape)
            x_hat = normalized.reshape(-1, self.normalized_shape)
            gain = self.gain.value
            grad_gain = (rows * x_hat).sum(dim=0)
            grad_bias = rows.sum(dim=0)
            grad_normalized = rows * gain
            mean_grad = grad_normalized.mean(dim=-1, keepdim=True)
            mean_grad_x_hat = (grad_normalized * x_hat).mean(dim=-1, keepdim=True)
            grad_input = inverse_std.reshape(-1, 1) * (
                grad_normalized - mean_grad - x_hat * mean_grad_x_hat
            )
            self.gain.grad.add_(grad_gain)
            self.bias.grad.add_(grad_bias)
            return grad_input.reshape(input_shape)
        finally:
            self._normalized = None
            self._inverse_std = None
            self._input_shape = None


class GELU:
    """Gaussian error linear unit, using the exact erf form."""

    def __init__(self) -> None:
        self._input: torch.Tensor | None = None

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        self._input = inputs.clone()
        return 0.5 * inputs * (1.0 + torch.erf(inputs / math.sqrt(2.0)))

    def backward(self, grad_output: torch.Tensor) -> torch.Tensor:
        """Return dX for the exact GELU using its CDF and PDF."""
        if self._input is None:
            raise RuntimeError("GELU.backward requires a preceding forward")
        inputs = self._input
        try:
            if grad_output.shape != inputs.shape:
                raise ValueError(
                    f"grad_output shape {tuple(grad_output.shape)} does not match "
                    f"expected {tuple(inputs.shape)}"
                )
            cdf = 0.5 * (1.0 + torch.erf(inputs / math.sqrt(2.0)))
            density = torch.exp(-0.5 * inputs.square()) / math.sqrt(2.0 * math.pi)
            return grad_output * (cdf + inputs * density)
        finally:
            self._input = None
