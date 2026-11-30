"""Tests for the section 3.2 stage-2 training example."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from llm101.next_token import NEXT_TOKEN_PAIRS, pair_tensors
from llm101.stage2 import (
    ToyStack,
    load_checkpoint,
    save_checkpoint,
    train_stage_two,
)
from llm101.stage2 import (
    mean_cross_entropy as stage2_mean_cross_entropy,
)
from llm101.stage2 import (
    write_metrics as write_stage2_metrics,
)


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


def test_stage2_bias_probe_and_final_loss() -> None:
    """The output-bias probe matches the analytic gradient, and 200 steps finish."""
    model = ToyStack(seed=7)
    inputs, targets = pair_tensors()

    def loss_at(delta: float) -> float:
        original = float(model.output.bias[0].item())
        model.output.bias[0] = original + delta
        loss, _ = stage2_mean_cross_entropy(model.forward(inputs), targets)
        model.output.bias[0] = original
        return float(loss.item())

    minus = loss_at(-0.1)
    base = loss_at(0.0)
    plus = loss_at(0.1)
    central = (plus - minus) / 0.2
    _, grad_logits = stage2_mean_cross_entropy(model.forward(inputs), targets)
    analytic = float(grad_logits.sum(dim=0)[0].item())

    assert minus == pytest.approx(6.238286495, abs=1e-6)
    assert base == pytest.approx(6.238471985, abs=1e-6)
    assert plus == pytest.approx(6.238677502, abs=1e-6)
    assert central == pytest.approx(0.001955032, abs=2e-5)
    assert analytic == pytest.approx(0.001953232, abs=1e-6)

    _, history = train_stage_two(steps=200, step_size=0.1)
    assert history[-1].mean_loss == pytest.approx(3.250809, abs=1e-5)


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
