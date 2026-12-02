"""A holder for one tensor and its gradient (chapter 3)."""

from __future__ import annotations

import torch


class Parameter:
    """A tensor value together with a gradient buffer of the same shape."""

    def __init__(self, value: torch.Tensor) -> None:
        if not isinstance(value, torch.Tensor):
            raise TypeError("Parameter value must be a torch.Tensor")
        if not value.is_floating_point():
            raise TypeError("Parameter value must have a floating-point dtype")
        if value.requires_grad:
            raise ValueError(
                "Parameter does not use autograd; requires_grad must be False"
            )
        self.value = value.clone()
        self.grad = torch.zeros_like(self.value)

    def zero_grad(self) -> None:
        """Clear the gradient in place so existing references stay valid."""
        self.grad.zero_()

    def numel(self) -> int:
        """Return the number of scalar entries in the value."""
        return self.value.numel()
