"""Train one chapter 3 stage and write its metrics.

Stage 2 trains the output Linear of a fresh toy stack; stage 3 repeats it
through Parameter.grad; stage 4 trains every parameter through layer backward.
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
    train_stage_eight,
    train_stage_five,
    train_stage_four,
    train_stage_seven,
    train_stage_six,
    train_stage_three,
    train_stage_two,
)
from llm101.stage2 import (
    write_metrics as write_stage2_metrics,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STAGE2_METRICS = PROJECT_ROOT / "artifacts" / "stages" / "metrics-stage-2.jsonl"
DEFAULT_STAGE2_CHECKPOINT = PROJECT_ROOT / "artifacts" / "stages" / "stage2.pt"
DEFAULT_STAGE3_METRICS = PROJECT_ROOT / "artifacts" / "stages" / "metrics-stage-3.jsonl"
DEFAULT_STAGE3_CHECKPOINT = PROJECT_ROOT / "artifacts" / "stages" / "stage3.pt"
DEFAULT_STAGE4_METRICS = PROJECT_ROOT / "artifacts" / "stages" / "metrics-stage-4.jsonl"
DEFAULT_STAGE4_CHECKPOINT = PROJECT_ROOT / "artifacts" / "stages" / "stage4.pt"
DEFAULT_STAGE5_METRICS = PROJECT_ROOT / "artifacts" / "stages" / "metrics-stage-5.jsonl"
DEFAULT_STAGE5_CHECKPOINT = PROJECT_ROOT / "artifacts" / "stages" / "stage5.pt"
DEFAULT_STAGE6_METRICS = PROJECT_ROOT / "artifacts" / "stages" / "metrics-stage-6.jsonl"
DEFAULT_STAGE6_CHECKPOINT = PROJECT_ROOT / "artifacts" / "stages" / "stage6.pt"
DEFAULT_STAGE7_METRICS = PROJECT_ROOT / "artifacts" / "stages" / "metrics-stage-7.jsonl"
DEFAULT_STAGE7_CHECKPOINT = PROJECT_ROOT / "artifacts" / "stages" / "stage7.pt"
DEFAULT_STAGE8_METRICS = PROJECT_ROOT / "artifacts" / "stages" / "metrics-stage-8.jsonl"
DEFAULT_STAGE8_CHECKPOINT = PROJECT_ROOT / "artifacts" / "stages" / "stage8.pt"
REPORT_STEPS = (0, 1, 2, 5, 10, 20, 50, 100, 200, 400)


def _line(label: str, value: object) -> None:
    print(f"{label:<22}{value}")


def _display_path(path: Path) -> Path:
    """Return a repository-relative path when the output lives in the repo."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT)
    except ValueError:
        return path


def _print_history(history: list[Stage2Metrics]) -> None:
    print(f"{'step':>4}  {'mean loss':>12}  {'grad norm':>12}")
    for step in REPORT_STEPS:
        if step >= len(history):
            continue
        record = history[step]
        print(f"{record.step:>4}  {record.mean_loss:>12.6f}  {record.grad_norm:>12.6f}")


def _report_checkpoint(path: Path, model: ToyStack) -> None:
    restored, metadata = load_checkpoint(
        path,
        expected_stage=metadata_stage(path),
        use_layer_norm=model.norm is not None,
        use_gelu=model.gelu is not None,
    )
    check = float(restored.forward(_inputs()).mean().item())
    expected = float(model.forward(_inputs()).mean().item())
    _line("checkpoint", _display_path(path))
    _line("reload match", abs(check - expected) < 1e-6)
    _line("reload step", metadata["step"])


def metadata_stage(path: Path) -> int:
    """Read the stage number stored in a checkpoint without restoring the model."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or "stage" not in payload:
        raise TypeError("not a toy-stack checkpoint")
    return int(payload["stage"])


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
        stage=2,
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
    _print_history(history)
    print()
    _line("final loss", f"{final.mean_loss:.6f}")
    _line("metrics", _display_path(metrics))
    _report_checkpoint(checkpoint, model)
    return model, history


def run_stage_three(
    *,
    from_checkpoint: Path,
    steps: int,
    step_size: float,
    metrics: Path,
    checkpoint: Path,
) -> tuple[ToyStack, list[Stage2Metrics]]:
    """Load stage2, train its output layer again, and save stage3."""
    model, history = train_stage_three(
        checkpoint=from_checkpoint,
        steps=steps,
        step_size=step_size,
    )
    write_stage2_metrics(history, metrics)
    save_checkpoint(
        checkpoint,
        model,
        step=steps,
        step_size=step_size,
        seed=7,
        stage=3,
    )
    total, trainable = model.parameter_counts()
    initial = history[0]
    final = history[-1]
    print(
        f"stage 3 | Parameter-wrapped output layer | {steps} steps | "
        f"{len(NEXT_TOKEN_PAIRS)} pairs"
    )
    _line("from checkpoint", _display_path(from_checkpoint))
    _line("step size", step_size)
    _line("total parameters", f"{total:,}")
    _line("trainable parameters", f"{trainable:,}")
    _line("frozen parameters", f"{total - trainable:,}")
    _line("initial loss", f"{initial.mean_loss:.6f}")
    print()
    _print_history(history)
    print()
    _line("final loss", f"{final.mean_loss:.6f}")
    _line("metrics", _display_path(metrics))
    _report_checkpoint(checkpoint, model)
    return model, history


def run_stage_four(
    *,
    from_checkpoint: Path,
    steps: int,
    step_size: float,
    metrics: Path,
    checkpoint: Path,
) -> tuple[ToyStack, list[Stage2Metrics]]:
    """Load stage2, train all parameters, and save stage4."""
    model, history = train_stage_four(
        checkpoint=from_checkpoint,
        steps=steps,
        step_size=step_size,
    )
    write_stage2_metrics(history, metrics)
    save_checkpoint(
        checkpoint,
        model,
        step=steps,
        step_size=step_size,
        seed=7,
        stage=4,
    )
    total = sum(parameter.numel() for parameter in model.parameters())
    initial = history[0]
    final = history[-1]
    print(
        f"stage 4 | all parameters trainable | {steps} steps | {len(NEXT_TOKEN_PAIRS)} pairs"
    )
    _line("from checkpoint", _display_path(from_checkpoint))
    _line("step size", step_size)
    _line("total parameters", f"{total:,}")
    _line("trainable parameters", f"{total:,}")
    _line("frozen parameters", "0")
    _line("initial loss", f"{initial.mean_loss:.6f}")
    print()
    _print_history(history)
    print()
    _line("final loss", f"{final.mean_loss:.6f}")
    _line("metrics", _display_path(metrics))
    _report_checkpoint(checkpoint, model)
    return model, history


def run_stage_five(
    *,
    from_checkpoint: Path,
    steps: int,
    step_size: float,
    metrics: Path,
    checkpoint: Path,
) -> tuple[ToyStack, list[Stage2Metrics]]:
    """Load stage2, insert LayerNorm, train all parameters, and save stage5."""
    model, history = train_stage_five(
        checkpoint=from_checkpoint,
        steps=steps,
        step_size=step_size,
    )
    write_stage2_metrics(history, metrics)
    save_checkpoint(
        checkpoint,
        model,
        step=steps,
        step_size=step_size,
        seed=7,
        stage=5,
    )
    total = sum(parameter.numel() for parameter in model.parameters())
    initial = history[0]
    final = history[-1]
    print(
        f"stage 5 | LayerNorm + all parameters | {steps} steps | {len(NEXT_TOKEN_PAIRS)} pairs"
    )
    _line("from checkpoint", _display_path(from_checkpoint))
    _line("step size", step_size)
    _line("total parameters", f"{total:,}")
    _line("trainable parameters", f"{total:,}")
    _line("frozen parameters", "0")
    _line("initial loss", f"{initial.mean_loss:.6f}")
    print()
    _print_history(history)
    print()
    _line("final loss", f"{final.mean_loss:.6f}")
    _line("metrics", _display_path(metrics))
    _report_checkpoint(checkpoint, model)
    return model, history


def run_stage_six(
    *,
    from_checkpoint: Path,
    steps: int,
    step_size: float,
    metrics: Path,
    checkpoint: Path,
) -> tuple[ToyStack, list[Stage2Metrics]]:
    """Load stage2, insert LayerNorm and GELU, and save stage6."""
    model, history = train_stage_six(
        checkpoint=from_checkpoint,
        steps=steps,
        step_size=step_size,
    )
    write_stage2_metrics(history, metrics)
    save_checkpoint(
        checkpoint,
        model,
        step=steps,
        step_size=step_size,
        seed=7,
        stage=6,
    )
    total = sum(parameter.numel() for parameter in model.parameters())
    initial = history[0]
    final = history[-1]
    print(
        f"stage 6 | LayerNorm + GELU + all parameters | {steps} steps | {len(NEXT_TOKEN_PAIRS)} pairs"
    )
    _line("from checkpoint", _display_path(from_checkpoint))
    _line("step size", step_size)
    _line("total parameters", f"{total:,}")
    _line("trainable parameters", f"{total:,}")
    _line("frozen parameters", "0")
    _line("initial loss", f"{initial.mean_loss:.6f}")
    print()
    _print_history(history)
    print()
    _line("final loss", f"{final.mean_loss:.6f}")
    _line("metrics", _display_path(metrics))
    _report_checkpoint(checkpoint, model)
    return model, history


def run_stage_seven(
    *,
    from_checkpoint: Path,
    steps: int,
    step_size: float,
    metrics: Path,
    checkpoint: Path,
) -> tuple[ToyStack, list[Stage2Metrics]]:
    """Load stage2, use stable softmax CE, and save stage7."""
    model, history = train_stage_seven(
        checkpoint=from_checkpoint,
        steps=steps,
        step_size=step_size,
    )
    write_stage2_metrics(history, metrics)
    save_checkpoint(
        checkpoint,
        model,
        step=steps,
        step_size=step_size,
        seed=7,
        stage=7,
    )
    total = sum(parameter.numel() for parameter in model.parameters())
    initial = history[0]
    final = history[-1]
    print(
        f"stage 7 | stable softmax CE + all parameters | {steps} steps | {len(NEXT_TOKEN_PAIRS)} pairs"
    )
    _line("from checkpoint", _display_path(from_checkpoint))
    _line("step size", step_size)
    _line("total parameters", f"{total:,}")
    _line("trainable parameters", f"{total:,}")
    _line("frozen parameters", "0")
    _line("initial loss", f"{initial.mean_loss:.6f}")
    print()
    _print_history(history)
    print()
    _line("final loss", f"{final.mean_loss:.6f}")
    _line("metrics", _display_path(metrics))
    _report_checkpoint(checkpoint, model)
    return model, history


def run_stage_eight(
    *,
    from_checkpoint: Path,
    steps: int,
    step_size: float,
    metrics: Path,
    checkpoint: Path,
) -> tuple[ToyStack, list[Stage2Metrics]]:
    """Load stage2, run the final stable-CE training, and save stage8."""
    model, history = train_stage_eight(
        checkpoint=from_checkpoint,
        steps=steps,
        step_size=step_size,
    )
    write_stage2_metrics(history, metrics)
    save_checkpoint(
        checkpoint,
        model,
        step=steps,
        step_size=step_size,
        seed=7,
        stage=8,
    )
    total = sum(parameter.numel() for parameter in model.parameters())
    initial = history[0]
    final = history[-1]
    print(
        f"stage 8 | final stable CE + all parameters | {steps} steps | "
        f"{len(NEXT_TOKEN_PAIRS)} pairs"
    )
    _line("from checkpoint", _display_path(from_checkpoint))
    _line("step size", step_size)
    _line("total parameters", f"{total:,}")
    _line("trainable parameters", f"{total:,}")
    _line("frozen parameters", "0")
    _line("initial loss", f"{initial.mean_loss:.6f}")
    print()
    _print_history(history)
    print()
    _line("final loss", f"{final.mean_loss:.6f}")
    _line("metrics", _display_path(metrics))
    _report_checkpoint(checkpoint, model)
    return model, history


def _inputs() -> torch.Tensor:
    return torch.tensor([pair[0] for pair in NEXT_TOKEN_PAIRS], dtype=torch.long)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, default=2)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--step-size", type=float, default=DEFAULT_STEP_SIZE)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--from-checkpoint", type=Path, default=DEFAULT_STAGE2_CHECKPOINT
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()

    if args.stage == 1:
        parser.error(
            "section 3.1 only evaluates fixed weights; run scripts/loss_report.py"
        )
    if args.stage not in (2, 3, 4, 5, 6, 7, 8):
        raise NotImplementedError(
            f"unsupported stage {args.stage}; implemented stages are 2-8"
        )
    steps = args.steps if args.steps is not None else (400 if args.stage == 8 else 200)
    if steps <= 0:
        parser.error("--steps must be positive")
    if args.step_size <= 0:
        parser.error("--step-size must be positive")

    if args.stage == 2:
        run_stage_two(
            steps=steps,
            step_size=args.step_size,
            seed=args.seed,
            metrics=args.output or DEFAULT_STAGE2_METRICS,
            checkpoint=args.checkpoint or DEFAULT_STAGE2_CHECKPOINT,
        )
    elif args.stage == 3:
        run_stage_three(
            from_checkpoint=args.from_checkpoint,
            steps=steps,
            step_size=args.step_size,
            metrics=args.output or DEFAULT_STAGE3_METRICS,
            checkpoint=args.checkpoint or DEFAULT_STAGE3_CHECKPOINT,
        )
    elif args.stage == 4:
        run_stage_four(
            from_checkpoint=args.from_checkpoint,
            steps=steps,
            step_size=args.step_size,
            metrics=args.output or DEFAULT_STAGE4_METRICS,
            checkpoint=args.checkpoint or DEFAULT_STAGE4_CHECKPOINT,
        )
    elif args.stage == 5:
        run_stage_five(
            from_checkpoint=args.from_checkpoint,
            steps=steps,
            step_size=args.step_size,
            metrics=args.output or DEFAULT_STAGE5_METRICS,
            checkpoint=args.checkpoint or DEFAULT_STAGE5_CHECKPOINT,
        )
    elif args.stage == 6:
        run_stage_six(
            from_checkpoint=args.from_checkpoint,
            steps=steps,
            step_size=args.step_size,
            metrics=args.output or DEFAULT_STAGE6_METRICS,
            checkpoint=args.checkpoint or DEFAULT_STAGE6_CHECKPOINT,
        )
    elif args.stage == 7:
        run_stage_seven(
            from_checkpoint=args.from_checkpoint,
            steps=steps,
            step_size=args.step_size,
            metrics=args.output or DEFAULT_STAGE7_METRICS,
            checkpoint=args.checkpoint or DEFAULT_STAGE7_CHECKPOINT,
        )
    else:
        run_stage_eight(
            from_checkpoint=args.from_checkpoint,
            steps=steps,
            step_size=args.step_size,
            metrics=args.output or DEFAULT_STAGE8_METRICS,
            checkpoint=args.checkpoint or DEFAULT_STAGE8_CHECKPOINT,
        )


if __name__ == "__main__":
    main()
