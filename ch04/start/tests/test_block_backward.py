"""Red test for section 4.4: the transformer block backward is not implemented."""

from __future__ import annotations

import torch

from llm101.model import GPTConfig, TransformerBlock


def test_block_backward_returns_input_gradients() -> None:
    """TODO 4.4: TransformerBlock.backward returns gradients for its input."""
    config = GPTConfig(
        vocab_size=7,
        d_model=4,
        n_layers=2,
        n_heads=2,
        d_ff=8,
        max_seq_len=4,
    )
    block = TransformerBlock(
        config,
        generator=torch.Generator().manual_seed(1),
        dtype=torch.float64,
    )
    inputs = torch.randn(
        2, 3, 4, generator=torch.Generator().manual_seed(2), dtype=torch.float64
    )
    outputs, _ = block.forward(inputs)

    grad_inputs = block.backward(torch.ones_like(outputs))

    assert grad_inputs.shape == inputs.shape
