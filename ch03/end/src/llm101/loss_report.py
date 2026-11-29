"""Evaluate chapter 2's fixed weights and another random initialization.

Section 3.1 does not train anything. It only measures the average loss on the
small next-token dataset so the reader can compare parameter settings.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from llm101.model import GPTConfig, TinyGPT
from llm101.next_token import pair_tensors

FIXED_SEED = 7
RANDOM_SEED = 1
MODEL_CONFIG = GPTConfig(
    vocab_size=512,
    d_model=16,
    n_layers=2,
    n_heads=2,
    d_ff=32,
    max_seq_len=16,
)
UNIFORM_LOSS = math.log(MODEL_CONFIG.vocab_size)


@dataclass(frozen=True)
class LossRow:
    """One parameter setting and its average loss on the small dataset."""

    name: str
    seed: int | None
    loss: float


def average_loss(seed: int) -> float:
    """Return the mean negative log-probability of the target tokens."""
    model = TinyGPT(
        MODEL_CONFIG,
        generator=torch.Generator().manual_seed(seed),
    )
    inputs, targets = pair_tensors()
    logits = model.forward(inputs[:, None])[:, 0, :]
    log_probabilities = torch.log_softmax(logits, dim=-1)
    selected = log_probabilities.gather(1, targets[:, None]).squeeze(1)
    return float(-selected.mean().item())


def build_report() -> list[LossRow]:
    """Compare chapter 2's fixed weights with another random initialization."""
    return [
        LossRow("第 2 章固定权重（seed 7）", FIXED_SEED, average_loss(FIXED_SEED)),
        LossRow("另一组随机权重（seed 1）", RANDOM_SEED, average_loss(RANDOM_SEED)),
        LossRow("均匀预测（参照）", None, UNIFORM_LOSS),
    ]
