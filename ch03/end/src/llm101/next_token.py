"""The fixed next-token pairs used by chapter 3."""

from __future__ import annotations

import torch

NEXT_TOKEN_PAIRS: tuple[tuple[int, int], ...] = (
    (366, 185),
    (185, 186),
    (186, 21),
    (21, 2),
    (365, 184),
    (184, 207),
    (207, 2),
)


def pair_tensors() -> tuple[torch.Tensor, torch.Tensor]:
    """Return the fixed input and target ids as long tensors."""
    inputs = torch.tensor([pair[0] for pair in NEXT_TOKEN_PAIRS], dtype=torch.long)
    targets = torch.tensor([pair[1] for pair in NEXT_TOKEN_PAIRS], dtype=torch.long)
    return inputs, targets
