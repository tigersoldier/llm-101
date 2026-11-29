"""Section 3.2: train the output layer of the toy stack on 7 next-token pairs.

The toy stack is deliberately tiny and only sees the last token. ``stage2`` is
the shared starting point for sections 3.3-3.8; it stays on raw tensors until
3.3 introduces ``Parameter``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from llm101.layers import Embedding, Linear

VOCAB_SIZE = 512
MODEL_WIDTH = 16
HIDDEN_WIDTH = 32
SEED = 7
DEFAULT_STEPS = 200
DEFAULT_STEP_SIZE = 0.1

NEXT_TOKEN_PAIRS: tuple[tuple[int, int], ...] = (
    (366, 185),
    (185, 186),
    (186, 21),
    (21, 2),
    (365, 184),
    (184, 207),
    (207, 2),
)


@dataclass(frozen=True)
class Stage2Metrics:
    """One training step of the stage-2 output layer."""

    step: int
    mean_loss: float
    grad_norm: float

    def as_dict(self) -> dict[str, float | int]:
        """Return a JSON-serialisable record."""
        return {
            "step": self.step,
            "mean_loss": self.mean_loss,
            "grad_norm": self.grad_norm,
        }


class ToyStack:
    """Embedding -> Linear -> Linear, with only the last layer trained."""

    def __init__(self, *, seed: int = SEED) -> None:
        generator = torch.Generator().manual_seed(seed)
        self.embedding = Embedding(VOCAB_SIZE, MODEL_WIDTH, generator=generator)
        self.hidden = Linear(MODEL_WIDTH, HIDDEN_WIDTH, generator=generator)
        self.output = Linear(HIDDEN_WIDTH, VOCAB_SIZE, generator=generator)

    def hidden_activations(self, last_ids: torch.Tensor) -> torch.Tensor:
        """Return the frozen hidden activations for the last-token ids."""
        embedded = self.embedding.forward(last_ids)
        return self.hidden.forward(embedded)

    def forward(self, last_ids: torch.Tensor) -> torch.Tensor:
        """Return logits whose shape is ``[number of pairs, 512]``."""
        return self.output.forward(self.hidden_activations(last_ids))

    def parameter_counts(self) -> tuple[int, int]:
        """Return ``(total, trainable)`` counts for the stage-2 model."""
        total = (
            self.embedding.weight.numel()
            + self.hidden.weight.numel()
            + self.hidden.bias.numel()
            + self.output.weight.numel()
            + self.output.bias.numel()
        )
        trainable = self.output.weight.numel() + self.output.bias.numel()
        return total, trainable


def pair_tensors() -> tuple[torch.Tensor, torch.Tensor]:
    """Return the fixed input and target ids as long tensors."""
    inputs = torch.tensor([pair[0] for pair in NEXT_TOKEN_PAIRS], dtype=torch.long)
    targets = torch.tensor([pair[1] for pair in NEXT_TOKEN_PAIRS], dtype=torch.long)
    return inputs, targets


def mean_cross_entropy(
    logits: torch.Tensor, targets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return mean cross entropy and its gradient for the stage-2 data.

    This is a temporary, intentionally simple implementation used before 3.7;
    it does not subtract the row maximum and is not the final stable loss.
    """
    if logits.ndim != 2:
        raise ValueError("stage-2 logits must have shape [pairs, vocabulary]")
    if targets.shape != (logits.shape[0],):
        raise ValueError("stage-2 targets must have shape [pairs]")
    exponential = torch.exp(logits)
    probabilities = exponential / exponential.sum(dim=-1, keepdim=True)
    target_probabilities = probabilities.gather(1, targets[:, None]).squeeze(1)
    loss = -torch.log(target_probabilities).mean()
    gradient = probabilities.clone()
    rows = torch.arange(targets.numel())
    gradient[rows, targets] -= 1.0
    gradient /= targets.numel()
    return loss, gradient


def train_stage_two(
    *,
    steps: int = DEFAULT_STEPS,
    step_size: float = DEFAULT_STEP_SIZE,
    seed: int = SEED,
) -> tuple[ToyStack, list[Stage2Metrics]]:
    """Train only the output Linear layer and return the model and history."""
    if steps <= 0:
        raise ValueError("steps must be positive")
    if step_size <= 0.0:
        raise ValueError("step_size must be positive")
    model = ToyStack(seed=seed)
    inputs, targets = pair_tensors()
    history: list[Stage2Metrics] = []

    for step in range(steps + 1):
        logits = model.forward(inputs)
        loss, grad_logits = mean_cross_entropy(logits, targets)
        activations = model.hidden_activations(inputs)
        grad_weight = activations.T @ grad_logits
        grad_bias = grad_logits.sum(dim=0)
        grad_norm = torch.sqrt(grad_weight.square().sum() + grad_bias.square().sum())
        history.append(
            Stage2Metrics(
                step=step,
                mean_loss=float(loss.item()),
                grad_norm=float(grad_norm.item()),
            )
        )
        if step == steps:
            break
        model.output.weight -= step_size * grad_weight
        model.output.bias -= step_size * grad_bias

    return model, history


def save_checkpoint(
    path: str | Path,
    model: ToyStack,
    *,
    step: int,
    step_size: float,
    seed: int,
) -> None:
    """Save the stage-2 tensors and the metadata needed to continue."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 1,
            "stage": 2,
            "seed": seed,
            "step": step,
            "step_size": step_size,
            "embedding": model.embedding.weight.clone(),
            "hidden_weight": model.hidden.weight.clone(),
            "hidden_bias": model.hidden.bias.clone(),
            "output_weight": model.output.weight.clone(),
            "output_bias": model.output.bias.clone(),
        },
        target,
    )


def load_checkpoint(path: str | Path) -> tuple[ToyStack, dict[str, float | int]]:
    """Restore a stage-2 model and its metadata."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("stage") != 2:
        raise ValueError("not a stage-2 checkpoint")
    model = ToyStack(seed=int(payload["seed"]))
    model.embedding.weight.copy_(payload["embedding"])
    model.hidden.weight.copy_(payload["hidden_weight"])
    model.hidden.bias.copy_(payload["hidden_bias"])
    model.output.weight.copy_(payload["output_weight"])
    model.output.bias.copy_(payload["output_bias"])
    metadata = {
        "step": int(payload["step"]),
        "step_size": float(payload["step_size"]),
        "seed": int(payload["seed"]),
    }
    return model, metadata


def write_metrics(history: list[Stage2Metrics], path: str | Path) -> None:
    """Write one JSON object per line for the figure renderer."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(record.as_dict(), ensure_ascii=False, sort_keys=True)
        for record in history
    ]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
