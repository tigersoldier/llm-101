"""A named holder for one tensor and its gradient (chapter 3)."""

from __future__ import annotations

import torch


class Parameter:
    """A tensor value together with a gradient buffer of the same shape."""

    def __init__(self, value: torch.Tensor) -> None:
        raise NotImplementedError("TODO 3.3: hold value and grad")

    def zero_grad(self) -> None:
        raise NotImplementedError("TODO 3.3")

    def numel(self) -> int:
        raise NotImplementedError("TODO 3.3")
