"""Sections 3.2/3.3: train the output layer of the toy stack on 7 next-token pairs.

The toy stack is deliberately tiny and only sees the last token. ``stage2`` is
the shared starting point for sections 3.3-3.8; sections 3.3 and 3.4 add
Parameter-based loops without changing the training math.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch

from llm101.layers import GELU, Embedding, LayerNorm, Linear
from llm101.losses import softmax_cross_entropy
from llm101.next_token import pair_tensors
from llm101.parameters import Parameter

VOCAB_SIZE = 512
MODEL_WIDTH = 16
HIDDEN_WIDTH = 32
SEED = 7
DEFAULT_STEPS = 200
DEFAULT_STEP_SIZE = 0.1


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
    """Embedding -> [LayerNorm] -> Linear -> Linear."""

    def __init__(
        self,
        *,
        seed: int = SEED,
        use_layer_norm: bool = False,
        use_gelu: bool = False,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        generator = torch.Generator().manual_seed(seed)
        self.embedding = Embedding(
            VOCAB_SIZE, MODEL_WIDTH, generator=generator, dtype=dtype
        )
        self.norm: LayerNorm | None = (
            LayerNorm(MODEL_WIDTH, dtype=dtype) if use_layer_norm else None
        )
        self.hidden = Linear(
            MODEL_WIDTH, HIDDEN_WIDTH, generator=generator, dtype=dtype
        )
        self.gelu: GELU | None = GELU() if use_gelu else None
        self.output = Linear(HIDDEN_WIDTH, VOCAB_SIZE, generator=generator, dtype=dtype)

    def hidden_activations(self, last_ids: torch.Tensor) -> torch.Tensor:
        """Return the frozen hidden activations for the last-token ids."""
        embedded = self.embedding.forward(last_ids)
        if self.norm is not None:
            embedded = self.norm.forward(embedded)
        hidden = self.hidden.forward(embedded)
        if self.gelu is not None:
            hidden = self.gelu.forward(hidden)
        return hidden

    def forward_sequence(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Return logits for every position, shape ``[B, T, vocab]``."""
        if token_ids.ndim != 2:
            raise ValueError("sequence ids must have shape [B, T]")
        embedded = self.embedding.forward(token_ids)
        if self.norm is not None:
            embedded = self.norm.forward(embedded)
        hidden = self.hidden.forward(embedded)
        if self.gelu is not None:
            hidden = self.gelu.forward(hidden)
        return self.output.forward(hidden)

    def forward(self, last_ids: torch.Tensor) -> torch.Tensor:
        """Return logits whose shape is ``[number of pairs, 512]``."""
        return self.output.forward(self.hidden_activations(last_ids))

    def parameters(self) -> tuple[Parameter, ...]:
        """Return every parameter in this toy stack."""
        parameters = [
            *self.embedding.parameters(),
            *self.hidden.parameters(),
            *self.output.parameters(),
        ]
        if self.norm is not None:
            parameters.extend(self.norm.parameters())
        return tuple(parameters)

    def parameter_counts(self) -> tuple[int, int]:
        """Return ``(total, trainable)`` counts for the stage-2 model."""
        total = sum(parameter.numel() for parameter in self.parameters())
        trainable = self.output.weight.numel() + self.output.bias.numel()
        return total, trainable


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


def _output_gradients(
    model: ToyStack, inputs: torch.Tensor, targets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the loss and the output layer's local weight/bias gradients."""
    logits = model.forward(inputs)
    loss, grad_logits = mean_cross_entropy(logits, targets)
    activations = model.hidden_activations(inputs)
    return loss, activations.T @ grad_logits, grad_logits.sum(dim=0)


def _train_output_layer(
    model: ToyStack,
    *,
    steps: int,
    step_size: float,
) -> list[Stage2Metrics]:
    """Stage-2 loop: keep the output gradients in local variables."""
    if steps <= 0:
        raise ValueError("steps must be positive")
    if step_size <= 0.0:
        raise ValueError("step_size must be positive")
    inputs, targets = pair_tensors()
    history: list[Stage2Metrics] = []

    for step in range(steps + 1):
        loss, grad_weight, grad_bias = _output_gradients(model, inputs, targets)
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
        model.output.weight.value -= step_size * grad_weight
        model.output.bias.value -= step_size * grad_bias

    return history


def _train_output_layer_parameter(
    model: ToyStack,
    *,
    steps: int,
    step_size: float,
) -> list[Stage2Metrics]:
    """Stage-3 loop: accumulate into Parameter.grad and clear it each step."""
    if steps <= 0:
        raise ValueError("steps must be positive")
    if step_size <= 0.0:
        raise ValueError("step_size must be positive")
    inputs, targets = pair_tensors()
    history: list[Stage2Metrics] = []
    weight = model.output.weight
    bias = model.output.bias

    for step in range(steps + 1):
        loss, grad_weight, grad_bias = _output_gradients(model, inputs, targets)
        weight.zero_grad()
        bias.zero_grad()
        weight.grad += grad_weight
        bias.grad += grad_bias
        grad_norm = torch.sqrt(weight.grad.square().sum() + bias.grad.square().sum())
        history.append(
            Stage2Metrics(
                step=step,
                mean_loss=float(loss.item()),
                grad_norm=float(grad_norm.item()),
            )
        )
        if step == steps:
            break
        weight.value -= step_size * weight.grad
        bias.value -= step_size * bias.grad

    return history


def train_stage_two(
    *,
    steps: int = DEFAULT_STEPS,
    step_size: float = DEFAULT_STEP_SIZE,
    seed: int = SEED,
) -> tuple[ToyStack, list[Stage2Metrics]]:
    """Train only the output Linear layer from a fresh toy stack."""
    model = ToyStack(seed=seed)
    history = _train_output_layer(model, steps=steps, step_size=step_size)
    return model, history


def train_stage_three(
    *,
    checkpoint: str | Path,
    steps: int = DEFAULT_STEPS,
    step_size: float = DEFAULT_STEP_SIZE,
) -> tuple[ToyStack, list[Stage2Metrics]]:
    """Load stage2 and retrain its output layer through Parameter buffers."""
    model, _ = load_checkpoint(checkpoint)
    history = _train_output_layer_parameter(model, steps=steps, step_size=step_size)
    return model, history


def _train_all_parameters(
    model: ToyStack,
    *,
    steps: int,
    step_size: float,
    loss_function: Callable[
        [torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]
    ] = mean_cross_entropy,
) -> list[Stage2Metrics]:
    """Train every layer through its backward pass."""
    if steps <= 0:
        raise ValueError("steps must be positive")
    if step_size <= 0.0:
        raise ValueError("step_size must be positive")
    inputs, targets = pair_tensors()
    parameters = model.parameters()
    history: list[Stage2Metrics] = []

    for step in range(steps + 1):
        for parameter in parameters:
            parameter.zero_grad()
        logits = model.forward(inputs)
        loss, grad_logits = loss_function(logits, targets)
        grad_hidden = model.output.backward(grad_logits)
        if model.gelu is not None:
            grad_hidden = model.gelu.backward(grad_hidden)
        grad_embedded = model.hidden.backward(grad_hidden)
        if model.norm is not None:
            grad_embedded = model.norm.backward(grad_embedded)
        model.embedding.backward(grad_embedded)
        grad_norm = torch.sqrt(
            sum(parameter.grad.square().sum() for parameter in parameters)
        )
        history.append(
            Stage2Metrics(
                step=step,
                mean_loss=float(loss.item()),
                grad_norm=float(grad_norm.item()),
            )
        )
        if step == steps:
            break
        for parameter in parameters:
            parameter.value -= step_size * parameter.grad

    return history


def train_stage_four(
    *,
    checkpoint: str | Path,
    steps: int = DEFAULT_STEPS,
    step_size: float = DEFAULT_STEP_SIZE,
) -> tuple[ToyStack, list[Stage2Metrics]]:
    """Load stage2 and train every parameter through the layer backward passes."""
    model, _ = load_checkpoint(checkpoint)
    history = _train_all_parameters(model, steps=steps, step_size=step_size)
    return model, history


def train_stage_five(
    *,
    checkpoint: str | Path,
    steps: int = DEFAULT_STEPS,
    step_size: float = DEFAULT_STEP_SIZE,
) -> tuple[ToyStack, list[Stage2Metrics]]:
    """Load stage2, insert LayerNorm, and train every parameter."""
    model, _ = load_checkpoint(checkpoint, use_layer_norm=True)
    history = _train_all_parameters(model, steps=steps, step_size=step_size)
    return model, history


def train_stage_six(
    *,
    checkpoint: str | Path,
    steps: int = DEFAULT_STEPS,
    step_size: float = DEFAULT_STEP_SIZE,
) -> tuple[ToyStack, list[Stage2Metrics]]:
    """Load stage2, insert LayerNorm and GELU, and train every parameter."""
    model, _ = load_checkpoint(checkpoint, use_layer_norm=True, use_gelu=True)
    history = _train_all_parameters(model, steps=steps, step_size=step_size)
    return model, history


def train_stage_seven(
    *,
    checkpoint: str | Path,
    steps: int = DEFAULT_STEPS,
    step_size: float = DEFAULT_STEP_SIZE,
) -> tuple[ToyStack, list[Stage2Metrics]]:
    """Load stage2 with LN+GELU and train using stable softmax cross entropy."""
    model, _ = load_checkpoint(checkpoint, use_layer_norm=True, use_gelu=True)
    history = _train_all_parameters(
        model,
        steps=steps,
        step_size=step_size,
        loss_function=softmax_cross_entropy,
    )
    return model, history


def train_stage_eight(
    *,
    checkpoint: str | Path,
    steps: int = 400,
    step_size: float = DEFAULT_STEP_SIZE,
) -> tuple[ToyStack, list[Stage2Metrics]]:
    """Run the same stage-7 stack for the chapter's final 400-step training."""
    return train_stage_seven(checkpoint=checkpoint, steps=steps, step_size=step_size)


def save_checkpoint(
    path: str | Path,
    model: ToyStack,
    *,
    step: int,
    step_size: float,
    seed: int,
    stage: int = 2,
) -> None:
    """Save a stage checkpoint with the metadata needed to continue."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "stage": stage,
        "seed": seed,
        "step": step,
        "step_size": step_size,
        "embedding": model.embedding.weight.value.clone(),
        "hidden_weight": model.hidden.weight.value.clone(),
        "hidden_bias": model.hidden.bias.value.clone(),
        "output_weight": model.output.weight.value.clone(),
        "output_bias": model.output.bias.value.clone(),
    }
    if model.norm is not None:
        payload["layer_norm_gain"] = model.norm.gain.value.clone()
        payload["layer_norm_bias"] = model.norm.bias.value.clone()
    torch.save(payload, target)


def load_checkpoint(
    path: str | Path,
    *,
    expected_stage: int | None = 2,
    use_layer_norm: bool = False,
    use_gelu: bool = False,
    dtype: torch.dtype = torch.float32,
) -> tuple[ToyStack, dict[str, float | int]]:
    """Restore a toy-stack checkpoint and its metadata."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise TypeError("not a toy-stack checkpoint")
    if expected_stage is not None and payload.get("stage") != expected_stage:
        raise ValueError(f"not a stage-{expected_stage} checkpoint")
    model = ToyStack(
        seed=int(payload["seed"]),
        use_layer_norm=use_layer_norm,
        use_gelu=use_gelu,
        dtype=dtype,
    )
    model.embedding.weight.value.copy_(payload["embedding"])
    model.hidden.weight.value.copy_(payload["hidden_weight"])
    model.hidden.bias.value.copy_(payload["hidden_bias"])
    model.output.weight.value.copy_(payload["output_weight"])
    model.output.bias.value.copy_(payload["output_bias"])
    if model.norm is not None:
        if "layer_norm_gain" in payload:
            model.norm.gain.value.copy_(payload["layer_norm_gain"])
        if "layer_norm_bias" in payload:
            model.norm.bias.value.copy_(payload["layer_norm_bias"])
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
