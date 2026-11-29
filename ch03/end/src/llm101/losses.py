"""Loss functions with explicit gradients (chapter 3)."""

from __future__ import annotations

import torch


def softmax_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return mean cross entropy and its gradient with respect to logits."""
    raise NotImplementedError("TODO 3.7: stable softmax cross entropy")
