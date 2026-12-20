"""Loss functions with explicit gradients (chapter 3)."""

from __future__ import annotations

import torch


def softmax(logits: torch.Tensor) -> torch.Tensor:
    """Return a numerically stable softmax over the last dimension."""
    if logits.ndim == 0:
        raise ValueError("softmax needs at least one dimension")
    if logits.shape[-1] == 0:
        raise ValueError("softmax needs a non-empty last dimension")
    if not logits.is_floating_point():
        raise TypeError("softmax requires a floating-point tensor")
    shifted = logits - logits.max(dim=-1, keepdim=True).values
    exponential = torch.exp(shifted)
    return exponential / exponential.sum(dim=-1, keepdim=True)


def softmax_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return mean cross entropy and its gradient with respect to logits.

    ``logits`` has shape ``[..., V]`` and ``targets`` has shape ``[...]`` with
    dtype ``torch.long``.  The returned gradient has the same shape as
    ``logits`` and is already averaged over all target positions.
    """
    if logits.ndim == 0:
        raise ValueError("logits need at least one dimension")
    if logits.shape[-1] == 0:
        raise ValueError("logits need a non-empty vocabulary dimension")
    if not logits.is_floating_point():
        raise TypeError("logits must have a floating-point dtype")
    expected_targets = logits.shape[:-1]
    if targets.shape != expected_targets:
        raise ValueError(
            f"targets shape {tuple(targets.shape)} does not match "
            f"expected {tuple(expected_targets)}"
        )
    if targets.dtype != torch.long:
        raise TypeError("targets must have dtype torch.long")
    if targets.numel() == 0:
        raise ValueError("targets must not be empty")
    vocabulary_size = logits.shape[-1]
    if bool((targets < 0).any()) or bool((targets >= vocabulary_size).any()):
        raise IndexError("target id is outside the vocabulary")

    flat_logits = logits.reshape(-1, vocabulary_size)
    flat_targets = targets.reshape(-1)
    shifted = flat_logits - flat_logits.max(dim=-1, keepdim=True).values
    exponential = torch.exp(shifted)
    sum_exponential = exponential.sum(dim=-1)
    target_logits = shifted.gather(1, flat_targets[:, None]).squeeze(1)
    loss = -(target_logits - torch.log(sum_exponential)).mean()

    probabilities = exponential / sum_exponential[:, None]
    gradient = probabilities.clone()
    rows = torch.arange(flat_targets.numel(), device=flat_targets.device)
    gradient[rows, flat_targets] -= 1.0
    gradient /= flat_targets.numel()
    return loss, gradient.reshape(logits.shape)
