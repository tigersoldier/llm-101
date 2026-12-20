"""Red test for section 4.5: TinyGPT backward and tied embeddings are missing."""

from __future__ import annotations

import torch

from llm101.model import GPTConfig, TinyGPT


def test_model_backward_records_tied_embedding_gradient() -> None:
    """TODO 4.5: TinyGPT.backward accumulates tied input/output gradients."""
    config = GPTConfig(
        vocab_size=7,
        d_model=4,
        n_layers=2,
        n_heads=2,
        d_ff=8,
        max_seq_len=4,
    )
    model = TinyGPT(
        config,
        generator=torch.Generator().manual_seed(1),
        dtype=torch.float64,
    )
    token_ids = torch.tensor([[1, 2, 3], [4, 5, 1]], dtype=torch.long)
    logits = model.forward(token_ids)
    grad_logits = torch.zeros_like(logits)
    grad_logits[..., 0] = 1.0

    model.backward(grad_logits)

    assert torch.any(model.token_embedding.weight.grad[6] != 0)
