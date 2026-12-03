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

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.shape[-1] != self.normalized_shape:
            raise ValueError("last dimension does not match normalized_shape")
        mean = inputs.mean(dim=-1, keepdim=True)
        variance = inputs.var(dim=-1, unbiased=False, keepdim=True)
        normalized = (inputs - mean) / torch.sqrt(variance + self.eps)
        return normalized * self.gain.value + self.bias.value

    def parameters(self) -> tuple[Parameter, ...]:
        """Return the gain and bias holders."""
        return (self.gain, self.bias)

    def backward(self, grad_output: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO 3.5: LayerNorm backward")


class GELU:
    """Smooth activation used inside the feed-forward block."""

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        cubic = inputs.pow(3)
        inner = math.sqrt(2.0 / math.pi) * (inputs + 0.044715 * cubic)
        return 0.5 * inputs * (1.0 + torch.tanh(inner))

    def backward(self, grad_output: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO 3.6: GELU backward")
