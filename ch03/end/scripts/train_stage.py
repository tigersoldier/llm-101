"""Train one chapter 3 stage and write its metrics.

Section 3.1 only evaluates fixed weights and does not train; stage 2 trains the
output Linear layer of the toy stack and produces the shared ``stage2``
checkpoint.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from llm101.next_token import NEXT_TOKEN_PAIRS
from llm101.stage2 import (
    DEFAULT_STEP_SIZE,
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
DEFAULT_STAGE2_METRICS = PROJECT_ROOT / "artifacts" / "stages" / "metrics-stage-2.jsonl"
DEFAULT_STAGE2_CHECKPOINT = PROJECT_ROOT / "artifacts" / "stages" / "stage2.pt"
REPORT_STEPS_STAGE2 = (0, 1, 2, 5, 10, 20, 50, 100, 200)


def _line(label: str, value: object) -> None:
    print(f"{label:<22}{value}")


def _display_path(path: Path) -> Path:
    """Return a repository-relative path when the output lives in the repo."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT)
    except ValueError:
        return path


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
    _line("seed", seed)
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
    parser.add_argument("--stage", type=int, default=2)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--step-size", type=float, default=DEFAULT_STEP_SIZE)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_STAGE2_CHECKPOINT)
    args = parser.parse_args()

    if args.stage == 1:
        parser.error(
            "section 3.1 only evaluates fixed weights; run scripts/loss_report.py"
        )
    if args.stage != 2:
        raise NotImplementedError(f"TODO 3.{args.stage}: only stage 2 is implemented")
    if args.steps <= 0:
        parser.error("--steps must be positive")
    if args.step_size <= 0:
        parser.error("--step-size must be positive")

    run_stage_two(
        steps=args.steps,
        step_size=args.step_size,
        seed=args.seed,
        metrics=args.output or DEFAULT_STAGE2_METRICS,
        checkpoint=args.checkpoint,
    )


if __name__ == "__main__":
    main()
