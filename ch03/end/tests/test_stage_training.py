"""Tests for the section 3.2/3.3 stage training examples."""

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
    train_stage_eight,
    train_stage_five,
    train_stage_four,
    train_stage_seven,
    train_stage_six,
    train_stage_three,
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
    embedding_before = model.embedding.weight.value.clone()
    hidden_weight_before = model.hidden.weight.value.clone()
    hidden_bias_before = model.hidden.bias.value.clone()
    output_before = model.output.weight.value.clone()

    model, history = train_stage_two(steps=20, step_size=0.1)

    assert history[-1].mean_loss < history[0].mean_loss
    assert torch.equal(model.embedding.weight.value, embedding_before)
    assert torch.equal(model.hidden.weight.value, hidden_weight_before)
    assert torch.equal(model.hidden.bias.value, hidden_bias_before)
    assert not torch.equal(model.output.weight.value, output_before)
    assert torch.count_nonzero(model.output.weight.grad) == 0
    assert torch.count_nonzero(model.output.bias.grad) == 0


def test_stage2_bias_probe_and_final_loss() -> None:
    """The output-bias probe matches the analytic gradient, and 200 steps finish."""
    model = ToyStack(seed=7)
    inputs, targets = pair_tensors()

    def loss_at(delta: float) -> float:
        original = float(model.output.bias.value[0].item())
        model.output.bias.value[0] = original + delta
        loss, _ = stage2_mean_cross_entropy(model.forward(inputs), targets)
        model.output.bias.value[0] = original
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


def _raw_output_layer_losses(
    checkpoint: Path, *, steps: int, step_size: float
) -> list[float]:
    """Train a raw-tensor copy of the output layer as a control."""
    model, _ = load_checkpoint(checkpoint)
    inputs, targets = pair_tensors()
    hidden = model.hidden_activations(inputs)
    weight = model.output.weight.value.clone()
    bias = model.output.bias.value.clone()
    losses: list[float] = []
    for step in range(steps + 1):
        logits = hidden @ weight + bias
        loss, grad_logits = stage2_mean_cross_entropy(logits, targets)
        losses.append(float(loss.item()))
        if step == steps:
            break
        weight -= step_size * (hidden.T @ grad_logits)
        bias -= step_size * grad_logits.sum(dim=0)
    return losses


def test_stage3_matches_raw_tensor_control(tmp_path: Path) -> None:
    """Parameter wrappers do not change the output-layer training numbers."""
    stage2_model, _ = train_stage_two(steps=3, step_size=0.1)
    stage2_path = tmp_path / "stage2.pt"
    save_checkpoint(
        stage2_path,
        stage2_model,
        step=3,
        step_size=0.1,
        seed=7,
        stage=2,
    )

    raw_losses = _raw_output_layer_losses(stage2_path, steps=20, step_size=0.1)
    _, history = train_stage_three(checkpoint=stage2_path, steps=20, step_size=0.1)

    assert [record.mean_loss for record in history] == pytest.approx(
        raw_losses, abs=1e-9
    )


def test_stage3_starts_from_stage2_and_saves(tmp_path: Path) -> None:
    """Stage 3 starts at stage2's final loss and saves a stage-3 checkpoint."""
    stage2_model, stage2_history = train_stage_two(steps=3, step_size=0.1)
    stage2_path = tmp_path / "stage2.pt"
    save_checkpoint(
        stage2_path,
        stage2_model,
        step=3,
        step_size=0.1,
        seed=7,
        stage=2,
    )

    stage3_model, stage3_history = train_stage_three(
        checkpoint=stage2_path,
        steps=3,
        step_size=0.1,
    )

    assert stage3_history[0].mean_loss == pytest.approx(
        stage2_history[-1].mean_loss, abs=1e-6
    )
    assert stage3_history[-1].mean_loss < stage3_history[0].mean_loss
    assert torch.count_nonzero(stage3_model.output.weight.grad) > 0
    assert torch.count_nonzero(stage3_model.output.bias.grad) > 0
    stage3_path = tmp_path / "stage3.pt"
    save_checkpoint(
        stage3_path,
        stage3_model,
        step=3,
        step_size=0.1,
        seed=7,
        stage=3,
    )
    restored, metadata = load_checkpoint(stage3_path, expected_stage=3)
    inputs, _ = pair_tensors()
    torch.testing.assert_close(restored.forward(inputs), stage3_model.forward(inputs))
    assert metadata["step"] == 3


def test_stage4_trains_every_parameter_from_stage2(tmp_path: Path) -> None:
    """Stage 4 starts at stage2's loss, updates all three layers, and reloads."""
    stage2_model, stage2_history = train_stage_two(steps=3, step_size=0.1)
    stage2_path = tmp_path / "stage2.pt"
    save_checkpoint(
        stage2_path,
        stage2_model,
        step=3,
        step_size=0.1,
        seed=7,
        stage=2,
    )

    stage4_model, history = train_stage_four(
        checkpoint=stage2_path,
        steps=5,
        step_size=0.1,
    )

    assert history[0].mean_loss == pytest.approx(stage2_history[-1].mean_loss, abs=1e-6)
    assert history[-1].mean_loss < history[0].mean_loss
    assert sum(parameter.numel() for parameter in stage4_model.parameters()) == 25_632
    for layer in (
        stage4_model.embedding,
        stage4_model.hidden,
        stage4_model.output,
    ):
        assert torch.count_nonzero(layer.weight.grad) > 0
    assert torch.count_nonzero(stage4_model.hidden.bias.grad) > 0
    assert torch.count_nonzero(stage4_model.output.bias.grad) > 0
    assert not torch.equal(
        stage4_model.embedding.weight.value,
        stage2_model.embedding.weight.value,
    )
    assert not torch.equal(
        stage4_model.hidden.weight.value, stage2_model.hidden.weight.value
    )
    assert not torch.equal(
        stage4_model.output.weight.value, stage2_model.output.weight.value
    )

    stage4_path = tmp_path / "stage4.pt"
    save_checkpoint(
        stage4_path,
        stage4_model,
        step=5,
        step_size=0.1,
        seed=7,
        stage=4,
    )
    restored, metadata = load_checkpoint(stage4_path, expected_stage=4)
    inputs, _ = pair_tensors()
    torch.testing.assert_close(restored.forward(inputs), stage4_model.forward(inputs))
    assert metadata["step"] == 5


def test_stage5_inserts_layer_norm_and_trains_everything(tmp_path: Path) -> None:
    """Stage 5 inserts LayerNorm, keeps stage2 weights, and saves the norm."""
    stage2_model, _ = train_stage_two(steps=3, step_size=0.1)
    stage2_path = tmp_path / "stage2.pt"
    save_checkpoint(
        stage2_path,
        stage2_model,
        step=3,
        step_size=0.1,
        seed=7,
        stage=2,
    )
    loaded, _ = load_checkpoint(stage2_path, use_layer_norm=True)
    assert loaded.norm is not None
    torch.testing.assert_close(
        loaded.embedding.weight.value, stage2_model.embedding.weight.value
    )
    torch.testing.assert_close(
        loaded.hidden.weight.value, stage2_model.hidden.weight.value
    )
    torch.testing.assert_close(
        loaded.output.weight.value, stage2_model.output.weight.value
    )

    stage5_model, history = train_stage_five(
        checkpoint=stage2_path,
        steps=5,
        step_size=0.1,
    )

    assert stage5_model.norm is not None
    assert sum(parameter.numel() for parameter in stage5_model.parameters()) == 25_664
    assert history[-1].mean_loss < history[0].mean_loss
    assert torch.count_nonzero(stage5_model.norm.gain.grad) > 0
    assert torch.count_nonzero(stage5_model.norm.bias.grad) > 0
    assert torch.count_nonzero(stage5_model.embedding.weight.grad) > 0

    stage5_path = tmp_path / "stage5.pt"
    save_checkpoint(
        stage5_path,
        stage5_model,
        step=5,
        step_size=0.1,
        seed=7,
        stage=5,
    )
    restored, metadata = load_checkpoint(
        stage5_path, expected_stage=5, use_layer_norm=True
    )
    inputs, _ = pair_tensors()
    torch.testing.assert_close(restored.forward(inputs), stage5_model.forward(inputs))
    assert metadata["step"] == 5


def test_stage6_inserts_layer_norm_and_gelu(tmp_path: Path) -> None:
    """Stage 6 adds both activation modules and round-trips the checkpoint."""
    stage2_model, _ = train_stage_two(steps=3, step_size=0.1)
    stage2_path = tmp_path / "stage2.pt"
    save_checkpoint(
        stage2_path,
        stage2_model,
        step=3,
        step_size=0.1,
        seed=7,
        stage=2,
    )

    loaded, _ = load_checkpoint(
        stage2_path,
        use_layer_norm=True,
        use_gelu=True,
    )
    torch.testing.assert_close(
        loaded.embedding.weight.value, stage2_model.embedding.weight.value
    )
    torch.testing.assert_close(
        loaded.hidden.weight.value, stage2_model.hidden.weight.value
    )
    torch.testing.assert_close(
        loaded.output.weight.value, stage2_model.output.weight.value
    )

    stage6_model, history = train_stage_six(
        checkpoint=stage2_path,
        steps=5,
        step_size=0.1,
    )

    assert stage6_model.norm is not None
    assert stage6_model.gelu is not None
    assert sum(parameter.numel() for parameter in stage6_model.parameters()) == 25_664
    assert history[-1].mean_loss < history[0].mean_loss
    assert torch.count_nonzero(stage6_model.embedding.weight.grad) > 0
    assert torch.count_nonzero(stage6_model.hidden.weight.grad) > 0
    assert torch.count_nonzero(stage6_model.output.weight.grad) > 0
    assert torch.count_nonzero(stage6_model.norm.gain.grad) > 0
    assert torch.count_nonzero(stage6_model.norm.bias.grad) > 0

    stage6_path = tmp_path / "stage6.pt"
    save_checkpoint(
        stage6_path,
        stage6_model,
        step=5,
        step_size=0.1,
        seed=7,
        stage=6,
    )
    restored, metadata = load_checkpoint(
        stage6_path,
        expected_stage=6,
        use_layer_norm=True,
        use_gelu=True,
    )
    inputs, _ = pair_tensors()
    torch.testing.assert_close(restored.forward(inputs), stage6_model.forward(inputs))
    assert metadata["step"] == 5


def test_stage7_uses_stable_ce_and_round_trips(tmp_path: Path) -> None:
    """Stage 7 trains the stage6 stack with stable softmax cross entropy."""
    stage2_model, _ = train_stage_two(steps=3, step_size=0.1)
    stage2_path = tmp_path / "stage2.pt"
    save_checkpoint(
        stage2_path,
        stage2_model,
        step=3,
        step_size=0.1,
        seed=7,
        stage=2,
    )

    stage7_model, history = train_stage_seven(
        checkpoint=stage2_path,
        steps=5,
        step_size=0.1,
    )

    assert stage7_model.norm is not None
    assert stage7_model.gelu is not None
    assert sum(parameter.numel() for parameter in stage7_model.parameters()) == 25_664
    assert history[-1].mean_loss < history[0].mean_loss
    assert torch.count_nonzero(stage7_model.embedding.weight.grad) > 0
    assert torch.count_nonzero(stage7_model.output.weight.grad) > 0

    stage7_path = tmp_path / "stage7.pt"
    save_checkpoint(
        stage7_path,
        stage7_model,
        step=5,
        step_size=0.1,
        seed=7,
        stage=7,
    )
    restored, metadata = load_checkpoint(
        stage7_path,
        expected_stage=7,
        use_layer_norm=True,
        use_gelu=True,
    )
    inputs, _ = pair_tensors()
    torch.testing.assert_close(restored.forward(inputs), stage7_model.forward(inputs))
    assert metadata["step"] == 5


def test_stage8_final_training_round_trips(tmp_path: Path) -> None:
    """Stage 8 uses the same stack and stable CE for its longer final run."""
    stage2_model, _ = train_stage_two(steps=3, step_size=0.1)
    stage2_path = tmp_path / "stage2.pt"
    save_checkpoint(
        stage2_path,
        stage2_model,
        step=3,
        step_size=0.1,
        seed=7,
        stage=2,
    )

    stage8_model, history = train_stage_eight(
        checkpoint=stage2_path,
        steps=5,
        step_size=0.1,
    )

    assert stage8_model.norm is not None
    assert stage8_model.gelu is not None
    assert sum(parameter.numel() for parameter in stage8_model.parameters()) == 25_664
    assert history[-1].mean_loss < history[0].mean_loss
    assert torch.count_nonzero(stage8_model.embedding.weight.grad) > 0
    assert torch.count_nonzero(stage8_model.output.weight.grad) > 0

    stage8_path = tmp_path / "stage8.pt"
    save_checkpoint(
        stage8_path,
        stage8_model,
        step=5,
        step_size=0.1,
        seed=7,
        stage=8,
    )
    restored, metadata = load_checkpoint(
        stage8_path,
        expected_stage=8,
        use_layer_norm=True,
        use_gelu=True,
    )
    inputs, _ = pair_tensors()
    torch.testing.assert_close(restored.forward(inputs), stage8_model.forward(inputs))
    assert metadata["step"] == 5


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
