"""Train one chapter 3 stage and write its metrics.

Stage 1 is the two-parameter teaching model from section 3.1. Later stages
will extend this script as the toy stack grows.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from llm101.stage1 import (
    DEFAULT_STEP_SIZE,
    DEFAULT_STEPS,
    IDEAL_BIAS,
    IDEAL_WEIGHT,
    StepMetrics,
    mean_cross_entropy,
    sample_losses,
    train_two_parameter,
    write_metrics,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METRICS = PROJECT_ROOT / "artifacts" / "stages" / "metrics-stage-1.jsonl"
REPORT_STEPS = (0, 1, 2, 5, 10, 20, 50)


def _line(label: str, value: object) -> None:
    print(f"{label:<18}{value}")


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
    write_metrics(history, output)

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
    for step in REPORT_STEPS:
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, default=1)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--step-size", type=float, default=DEFAULT_STEP_SIZE)
    parser.add_argument("--output", type=Path, default=DEFAULT_METRICS)
    args = parser.parse_args()

    if args.stage != 1:
        raise NotImplementedError(
            f"TODO 3.{args.stage}: only stage 1 is implemented in section 3.1"
        )
    if args.steps <= 0:
        parser.error("--steps must be positive")
    if args.step_size <= 0:
        parser.error("--step-size must be positive")
    run_stage_one(steps=args.steps, step_size=args.step_size, output=args.output)


if __name__ == "__main__":
    main()
