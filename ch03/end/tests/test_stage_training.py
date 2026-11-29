"""Tests for the section 3.1 two-parameter training example."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from llm101.gradcheck import finite_difference
from llm101.stage1 import (
    IDEAL_BIAS,
    IDEAL_WEIGHT,
    mean_cross_entropy,
    sample_losses,
    train_two_parameter,
    two_class_gradients,
    write_metrics,
)
from llm101.stage2 import (
    NEXT_TOKEN_PAIRS,
    ToyStack,
    load_checkpoint,
    pair_tensors,
    save_checkpoint,
    train_stage_two,
)
from llm101.stage2 import (
    mean_cross_entropy as stage2_mean_cross_entropy,
)
from llm101.stage2 import (
    write_metrics as write_stage2_metrics,
)


def test_hand_computed_losses() -> None:
    """The hand example has one low-loss sample and one high-loss sample."""
    loss_a, loss_b = sample_losses(0.0, 5.0)

    assert loss_a == pytest.approx(0.00671535, abs=1e-8)
    assert loss_b == pytest.approx(5.00671535, abs=1e-8)
    assert mean_cross_entropy(0.0, 5.0) == pytest.approx(2.50671535, abs=1e-8)
    assert mean_cross_entropy(IDEAL_WEIGHT, IDEAL_BIAS) == pytest.approx(
        0.00671535, abs=1e-8
    )


def test_gradients_match_finite_differences() -> None:
    """The two analytic gradients match central differences."""
    parameters = torch.tensor([0.0, 5.0], dtype=torch.float64)

    def loss() -> torch.Tensor:
        return torch.tensor(
            mean_cross_entropy(float(parameters[0]), float(parameters[1])),
            dtype=torch.float64,
        )

    numerical = finite_difference(parameters, loss)
    grad_weight, grad_bias = two_class_gradients(0.0, 5.0)
    torch.testing.assert_close(
        torch.tensor([grad_weight, grad_bias], dtype=torch.float64),
        numerical,
        atol=1e-9,
        rtol=1e-7,
    )


def test_training_reduces_mean_loss_and_trades_a_for_b() -> None:
    """Joint training lowers the mean by trading a little A loss for much less B loss."""
    history = train_two_parameter()

    assert len(history) == 51
    assert [record.step for record in history] == list(range(51))
    initial = history[0]
    final = history[-1]
    assert final.mean_loss < initial.mean_loss / 5
    assert final.loss_b < initial.loss_b
    assert final.loss_a > initial.loss_a
    assert final.weight < 0.0
    assert final.bias > 0.0
    assert final.mean_loss == pytest.approx(0.24307443, abs=1e-6)


def test_training_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="steps"):
        train_two_parameter(steps=0)
    with pytest.raises(ValueError, match="step_size"):
        train_two_parameter(step_size=0.0)


def test_write_metrics_round_trip(tmp_path: Path) -> None:
    """The renderer can replay the exact metrics written by the trainer."""
    history = train_two_parameter(steps=3)
    target = tmp_path / "metrics.jsonl"

    write_metrics(history, target)

    lines = target.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
    records = [json.loads(line) for line in lines]
    assert records[0]["step"] == 0
    assert records[-1]["step"] == 3
    assert set(records[0]) == {
        "step",
        "weight",
        "bias",
        "mean_loss",
        "loss_a",
        "loss_b",
        "grad_weight",
        "grad_bias",
    }


def test_stage2_initial_loss_and_counts() -> None:
    """Stage 2 starts at a uniform-ish loss with only the output layer trainable."""
    model = ToyStack(seed=7)
    inputs, targets = pair_tensors()
    loss, _ = stage2_mean_cross_entropy(model.forward(inputs), targets)

    assert len(NEXT_TOKEN_PAIRS) == 7
    assert model.forward(inputs).shape == (7, 512)
    assert model.parameter_counts() == (25_632, 16_896)
    assert float(loss.item()) == pytest.approx(6.238472, abs=1e-5)


def test_stage2_training_freezes_embedding_and_hidden_layer() -> None:
    """Only the output Linear changes; the two frozen layers stay identical."""
    model = ToyStack(seed=7)
    embedding_before = model.embedding.weight.clone()
    hidden_weight_before = model.hidden.weight.clone()
    hidden_bias_before = model.hidden.bias.clone()
    output_before = model.output.weight.clone()

    model, history = train_stage_two(steps=20, step_size=0.1)

    assert history[-1].mean_loss < history[0].mean_loss
    assert torch.equal(model.embedding.weight, embedding_before)
    assert torch.equal(model.hidden.weight, hidden_weight_before)
    assert torch.equal(model.hidden.bias, hidden_bias_before)
    assert not torch.equal(model.output.weight, output_before)


def test_stage2_checkpoint_round_trip(tmp_path: Path) -> None:
    """The saved stage2 tensors restore the same logits."""
    model, history = train_stage_two(steps=3, step_size=0.1)
    target = tmp_path / "stage2.pt"

    save_checkpoint(target, model, step=3, step_size=0.1, seed=7)
    restored, metadata = load_checkpoint(target)

    inputs, _ = pair_tensors()
    torch.testing.assert_close(restored.forward(inputs), model.forward(inputs))
    assert metadata == {"step": 3, "step_size": 0.1, "seed": 7}
    assert history[-1].step == 3


def test_stage2_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="steps"):
        train_stage_two(steps=0)
    with pytest.raises(ValueError, match="step_size"):
        train_stage_two(step_size=0.0)


def test_stage2_metrics_round_trip(tmp_path: Path) -> None:
    _, history = train_stage_two(steps=2)
    target = tmp_path / "metrics-stage-2.jsonl"

    write_stage2_metrics(history, target)

    lines = target.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    records = [json.loads(line) for line in lines]
    assert records[0]["step"] == 0
    assert records[-1]["step"] == 2
    assert set(records[0]) == {"step", "mean_loss", "grad_norm"}
