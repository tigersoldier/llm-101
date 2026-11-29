"""Section 3.1: a two-parameter next-token prediction example.

This is a deliberately small teaching model, not ``TinyGPT``. It predicts
between two tokens from one scalar context so every probability and gradient
can be checked by hand.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TwoClassSample:
    """One scalar context and the next-token id it should predict."""

    x: float
    target: int


@dataclass(frozen=True)
class StepMetrics:
    """The state and two sample losses after one training step."""

    step: int
    weight: float
    bias: float
    mean_loss: float
    loss_a: float
    loss_b: float
    grad_weight: float
    grad_bias: float

    def as_dict(self) -> dict[str, float | int]:
        """Return a JSON-serialisable record."""
        return {
            "step": self.step,
            "weight": self.weight,
            "bias": self.bias,
            "mean_loss": self.mean_loss,
            "loss_a": self.loss_a,
            "loss_b": self.loss_b,
            "grad_weight": self.grad_weight,
            "grad_bias": self.grad_bias,
        }


TWO_CLASS_SAMPLES: tuple[TwoClassSample, ...] = (
    TwoClassSample(x=1.0, target=1),
    TwoClassSample(x=2.0, target=0),
)
INITIAL_WEIGHT = 0.0
INITIAL_BIAS = 5.0
DEFAULT_STEP_SIZE = 0.1
DEFAULT_STEPS = 50
IDEAL_WEIGHT = -10.0
IDEAL_BIAS = 15.0


def sigmoid(score: float) -> float:
    """Return 1 / (1 + exp(-score)) without overflowing for large |score|."""
    if score >= 0.0:
        return 1.0 / (1.0 + math.exp(-score))
    exponential = math.exp(score)
    return exponential / (1.0 + exponential)


def two_class_probabilities(
    weight: float, bias: float, x: float
) -> tuple[float, float]:
    """Return ``(p(token 0), p(token 1))`` for one scalar context."""
    score = weight * x + bias
    probability_one = sigmoid(score)
    return 1.0 - probability_one, probability_one


def sample_loss(weight: float, bias: float, sample: TwoClassSample) -> float:
    """Return the cross entropy of one sample's target token."""
    probability_zero, probability_one = two_class_probabilities(weight, bias, sample.x)
    probability = probability_one if sample.target == 1 else probability_zero
    return -math.log(probability)


def sample_losses(weight: float, bias: float) -> tuple[float, float]:
    """Return the losses of samples A and B in fixed order."""
    loss_a = sample_loss(weight, bias, TWO_CLASS_SAMPLES[0])
    loss_b = sample_loss(weight, bias, TWO_CLASS_SAMPLES[1])
    return loss_a, loss_b


def mean_cross_entropy(weight: float, bias: float) -> float:
    """Return the mean cross entropy over both samples."""
    loss_a, loss_b = sample_losses(weight, bias)
    return (loss_a + loss_b) / 2.0


def two_class_gradients(weight: float, bias: float) -> tuple[float, float]:
    """Return the mean gradients of the loss with respect to weight and bias."""
    grad_weight = 0.0
    grad_bias = 0.0
    for sample in TWO_CLASS_SAMPLES:
        _, probability_one = two_class_probabilities(weight, bias, sample.x)
        local_gradient = (
            probability_one - 1.0 if sample.target == 1 else probability_one
        )
        grad_weight += local_gradient * sample.x
        grad_bias += local_gradient
    count = len(TWO_CLASS_SAMPLES)
    return grad_weight / count, grad_bias / count


def _metrics(step: int, weight: float, bias: float) -> StepMetrics:
    loss_a, loss_b = sample_losses(weight, bias)
    grad_weight, grad_bias = two_class_gradients(weight, bias)
    return StepMetrics(
        step=step,
        weight=weight,
        bias=bias,
        mean_loss=(loss_a + loss_b) / 2.0,
        loss_a=loss_a,
        loss_b=loss_b,
        grad_weight=grad_weight,
        grad_bias=grad_bias,
    )


def train_two_parameter(
    *,
    steps: int = DEFAULT_STEPS,
    step_size: float = DEFAULT_STEP_SIZE,
    initial_weight: float = INITIAL_WEIGHT,
    initial_bias: float = INITIAL_BIAS,
) -> list[StepMetrics]:
    """Run fixed-step gradient descent and return one record per step."""
    if steps <= 0:
        raise ValueError("steps must be positive")
    if step_size <= 0.0:
        raise ValueError("step_size must be positive")
    weight = initial_weight
    bias = initial_bias
    history = [_metrics(0, weight, bias)]
    for step in range(1, steps + 1):
        grad_weight, grad_bias = two_class_gradients(weight, bias)
        weight -= step_size * grad_weight
        bias -= step_size * grad_bias
        history.append(_metrics(step, weight, bias))
    return history


def write_metrics(history: list[StepMetrics], path: str | Path) -> None:
    """Write one JSON object per line so the figure renderer can replay it."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(record.as_dict(), ensure_ascii=False, sort_keys=True)
        for record in history
    ]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
