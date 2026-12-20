"""Causal multi-head self-attention with attention-context backward helpers."""

from __future__ import annotations

import math

import torch

from llm101.layers import Linear


def softmax_backward(
    weights: torch.Tensor,
    grad_weights: torch.Tensor,
) -> torch.Tensor:
    """Return the gradient with respect to softmax inputs.

    ``weights`` and ``grad_weights`` have shape ``[..., N]``; the softmax is
    taken over the last dimension.  Each row uses
    ``dS = A * (dA - sum(dA * A))``.
    """
    if weights.shape != grad_weights.shape:
        raise ValueError(
            f"grad_weights shape {tuple(grad_weights.shape)} does not match "
            f"weights shape {tuple(weights.shape)}"
        )
    if weights.ndim == 0:
        raise ValueError("softmax_backward needs at least one dimension")
    row_dot = (grad_weights * weights).sum(dim=-1, keepdim=True)
    return weights * (grad_weights - row_dot)


def attention_context_backward(
    weights: torch.Tensor,
    values: torch.Tensor,
    grad_context: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(grad_weights, grad_values, grad_scores)`` for ``O = A V``.

    ``weights`` has shape ``[..., T, T]``; ``values`` and ``grad_context``
    have shape ``[..., T, D]``.  Softmax runs over the last axis of weights.
    """
    if values.shape != grad_context.shape:
        raise ValueError(
            f"grad_context shape {tuple(grad_context.shape)} does not match "
            f"values shape {tuple(values.shape)}"
        )
    if grad_context.ndim < 2:
        raise ValueError("values and grad_context must have at least two dimensions")
    expected_weights = (*grad_context.shape[:-1], grad_context.shape[-2])
    if weights.shape != expected_weights:
        raise ValueError(
            f"weights shape {tuple(weights.shape)} does not match "
            f"expected {tuple(expected_weights)}"
        )
    grad_weights = grad_context @ values.transpose(-2, -1)
    grad_values = weights.transpose(-2, -1) @ grad_context
    grad_scores = softmax_backward(weights, grad_weights)
    return grad_weights, grad_values, grad_scores


def _split_heads(
    states: torch.Tensor,
    n_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """Split the feature dimension into heads."""
    states = states.reshape(*states.shape[:-1], n_heads, head_dim)
    return states.transpose(-3, -2)


class MultiHeadSelfAttention:
    """Scaled dot-product attention with a causal mask."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        generator: torch.Generator | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if d_model <= 0 or n_heads <= 0:
            raise ValueError("d_model and n_heads must be positive")
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = Linear(d_model, d_model, generator=generator, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, generator=generator, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, generator=generator, dtype=dtype)
        self.out_proj = Linear(d_model, d_model, generator=generator, dtype=dtype)

    def forward(
        self, inputs: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return the projected output plus Q/K/V and per-head weights."""
        if inputs.shape[-1] != self.d_model:
            raise ValueError("last dimension does not match d_model")

        q = self.q_proj.forward(inputs)
        k = self.k_proj.forward(inputs)
        v = self.v_proj.forward(inputs)

        q = _split_heads(q, self.n_heads, self.head_dim)
        k = _split_heads(k, self.n_heads, self.head_dim)
        v = _split_heads(v, self.n_heads, self.head_dim)

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        length = inputs.shape[-2]
        causal = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=inputs.device),
            diagonal=1,
        )
        scores = scores.masked_fill(causal, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        attended = weights @ v
        attended = attended.transpose(-3, -2).reshape(*inputs.shape)
        output = self.out_proj.forward(attended)
        return output, {"q": q, "k": k, "v": v, "weights": weights}
