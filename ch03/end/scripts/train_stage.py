"""Train one chapter 3 stage and write its metrics.

Stage 1 is the two-parameter teaching model from section 3.1. Stage 2 trains
only the output Linear layer of the toy stack and produces the shared
``stage2`` checkpoint.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from llm101.stage1 import (
    DEFAULT_STEP_SIZE,
    DEFAULT_STEPS,
    IDEAL_BIAS,
    IDEAL_WEIGHT,
    StepMetrics,
    mean_cross_entropy,
    sample_losses,
    train_two_parameter,
)
from llm101.stage1 import (
    write_metrics as write_stage1_metrics,
)
from llm101.stage2 import (
    NEXT_TOKEN_PAIRS,
    Stage2Metrics,
    ToyStack,
    load_checkpoint,
    save_checkpoint,
    train_stage_two,
)
from llm101.stage2 import (
    write_metrics as write_stage2_metrics,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STAGE1_METRICS = PROJECT_ROOT / "artifacts" / "stages" / "metrics-stage-1.jsonl"
DEFAULT_STAGE2_METRICS = PROJECT_ROOT / "artifacts" / "stages" / "metrics-stage-2.jsonl"
DEFAULT_STAGE2_CHECKPOINT = PROJECT_ROOT / "artifacts" / "stages" / "stage2.pt"
REPORT_STEPS_STAGE1 = (0, 1, 2, 5, 10, 20, 50)
REPORT_STEPS_STAGE2 = (0, 1, 2, 5, 10, 20, 50, 100, 200)


def _line(label: str, value: object) -> None:
    print(f"{label:<22}{value}")


def _display_path(path: Path) -> Path:
    """Return a repository-relative path when the output lives in the repo."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT)
    except ValueError:
        return path


def run_stage_one(
    *,
    steps: int,
    step_size: float,
    output: Path,
) -> list[StepMetrics]:
    """Train the two-parameter model and write its metrics."""
    history = train_two_parameter(steps=steps, step_size=step_size)
    write_stage1_metrics(history, output)

    initial = history[0]
    final = history[-1]
    loss_a, loss_b = sample_losses(initial.weight, initial.bias)
    ideal_loss = mean_cross_entropy(IDEAL_WEIGHT, IDEAL_BIAS)

    print(f"stage 1 | two-parameter next-token model | {steps} steps")
    _line("step size", step_size)
    _line("initial w,b", f"{initial.weight:.6f}, {initial.bias:.6f}")
    _line(
        "initial losses",
        f"A={loss_a:.6f}  B={loss_b:.6f}  mean={initial.mean_loss:.6f}",
    )
    _line("ideal w,b", f"{IDEAL_WEIGHT:.1f}, {IDEAL_BIAS:.1f}")
    _line("ideal mean loss", f"{ideal_loss:.6f}")
    print()
    print(f"{'step':>4}  {'w':>10}  {'b':>10}  {'L_A':>10}  {'L_B':>10}  {'mean':>10}")
    for step in REPORT_STEPS_STAGE1:
        if step >= len(history):
            continue
        record = history[step]
        print(
            f"{record.step:>4}  {record.weight:>10.6f}  {record.bias:>10.6f}  "
            f"{record.loss_a:>10.6f}  {record.loss_b:>10.6f}  {record.mean_loss:>10.6f}"
        )
    print()
    _line("final w,b", f"{final.weight:.6f}, {final.bias:.6f}")
    _line(
        "final losses",
        f"A={final.loss_a:.6f}  B={final.loss_b:.6f}  mean={final.mean_loss:.6f}",
    )
    _line("metrics", _display_path(output))
    return history


def run_stage_two(
    *,
    steps: int,
    step_size: float,
    seed: int,
    metrics: Path,
    checkpoint: Path,
) -> tuple[ToyStack, list[Stage2Metrics]]:
    """Train the stage-2 output layer, save metrics and the shared checkpoint."""
    model, history = train_stage_two(steps=steps, step_size=step_size, seed=seed)
    write_stage2_metrics(history, metrics)
    save_checkpoint(
        checkpoint,
        model,
        step=steps,
        step_size=step_size,
        seed=seed,
    )
    total, trainable = model.parameter_counts()
    initial = history[0]
    final = history[-1]
    print(
        f"stage 2 | toy stack output layer | {steps} steps | {len(NEXT_TOKEN_PAIRS)} pairs"
    )
    _line("step size", step_size)
    _line("total parameters", f"{total:,}")
    _line("trainable parameters", f"{trainable:,}")
    _line("frozen parameters", f"{total - trainable:,}")
    _line("trainable layer", "Linear(32, 512)")
    _line("initial loss", f"{initial.mean_loss:.6f}")
    print()
    print(f"{'step':>4}  {'mean loss':>12}  {'grad norm':>12}")
    for step in REPORT_STEPS_STAGE2:
        if step >= len(history):
            continue
        record = history[step]
        print(f"{record.step:>4}  {record.mean_loss:>12.6f}  {record.grad_norm:>12.6f}")
    print()
    _line("final loss", f"{final.mean_loss:.6f}")
    _line("metrics", _display_path(metrics))
    restored, metadata = load_checkpoint(checkpoint)
    check = float(restored.forward(_inputs()).mean().item())
    expected = float(model.forward(_inputs()).mean().item())
    _line("checkpoint", _display_path(checkpoint))
    _line("reload match", abs(check - expected) < 1e-6)
    _line("reload step", metadata["step"])
    return model, history


def _inputs() -> torch.Tensor:
    return torch.tensor([pair[0] for pair in NEXT_TOKEN_PAIRS], dtype=torch.long)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, default=1)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--step-size", type=float, default=DEFAULT_STEP_SIZE)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_STAGE2_CHECKPOINT)
    args = parser.parse_args()

    if args.stage not in (1, 2):
        raise NotImplementedError(
            f"TODO 3.{args.stage}: only stages 1 and 2 are implemented"
        )
    steps = args.steps
    if steps is None:
        steps = DEFAULT_STEPS if args.stage == 1 else 200
    if steps <= 0:
        parser.error("--steps must be positive")
    if args.step_size <= 0:
        parser.error("--step-size must be positive")

    if args.stage == 1:
        run_stage_one(
            steps=steps,
            step_size=args.step_size,
            output=args.output or DEFAULT_STAGE1_METRICS,
        )
    else:
        run_stage_two(
            steps=steps,
            step_size=args.step_size,
            seed=args.seed,
            metrics=args.output or DEFAULT_STAGE2_METRICS,
            checkpoint=args.checkpoint,
        )


if __name__ == "__main__":
    main()
