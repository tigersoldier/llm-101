"""Render the architecture and loss figures for one chapter 3 stage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

from llm101.stage1 import StepMetrics

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PROJECT_ROOT.parents[1]
DEFAULT_METRICS = PROJECT_ROOT / "artifacts" / "stages" / "metrics-stage-1.jsonl"
DEFAULT_OUTPUT_DIR = REPOSITORY_ROOT / "docs" / "assets" / "ch03"

INK = "#1f2937"
MUTED = "#64748b"
BORDER = "#cbd5e1"
PANEL = "#f8fafc"
BLUE = "#2563eb"
ORANGE = "#ea580c"
FONT = "system-ui, 'Noto Sans CJK SC', 'Noto Sans SC', sans-serif"

CENTER_X = 430.0
STAGE_ARROW = 34.0
BLOCK_PADDING = 10.0
TEXT_ASCENT = 0.97
TEXT_DESCENT = 0.30


def _text(
    x: float,
    y: float,
    value: str,
    *,
    size: int = 18,
    fill: str = INK,
    anchor: str = "middle",
    weight: str = "normal",
) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" '
        f'font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
        f'font-weight="{weight}">{escape(value)}</text>'
    )


def _line(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    color: str = MUTED,
    width: float = 1.5,
    dash: str | None = None,
    marker: bool = False,
) -> str:
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    marker_attr = ' marker-end="url(#arrow)"' if marker else ""
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{color}" stroke-width="{width}"{dash_attr}{marker_attr}/>'
    )


def _rect(
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    fill: str = PANEL,
    stroke: str = BORDER,
    stroke_width: float = 1.5,
    rx: float = 12.0,
) -> str:
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="{height:.1f}" '
        f'rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width}"/>'
    )


def _circle(cx: float, cy: float, radius: float, *, fill: str) -> str:
    return (
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius:.1f}" '
        f'fill="{fill}" stroke="#ffffff" stroke-width="2"/>'
    )


def _svg(width: int, height: int, content: list[str]) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img">\n'
        '<defs><marker id="arrow" markerWidth="10" markerHeight="8" refX="9" '
        'refY="4" orient="auto"><path d="M0,0 L10,4 L0,8 z" fill="#64748b"/></marker></defs>\n'
        '<rect width="100%" height="100%" fill="#ffffff"/>\n'
        + "\n".join(content)
        + "\n</svg>\n"
    )


def _frame_height(sizes: list[int], gaps: list[float]) -> float:
    """Return a framed block's height with equal ink padding top and bottom."""
    return (
        2 * BLOCK_PADDING
        + TEXT_ASCENT * sizes[0]
        + sum(gaps)
        + TEXT_DESCENT * sizes[-1]
    )


def _baselines(top: float, sizes: list[int], gaps: list[float]) -> list[float]:
    """Return the text baselines of a framed block whose frame starts at ``top``."""
    baselines = [top + BLOCK_PADDING + TEXT_ASCENT * sizes[0]]
    for gap in gaps:
        baselines.append(baselines[-1] + gap)
    return baselines


def _down_arrow(y: float) -> str:
    """Return the vertical stage arrow that starts at ``y``."""
    return _line(CENTER_X, y, CENTER_X, y + STAGE_ARROW, marker=True)


def load_metrics(path: Path) -> list[StepMetrics]:
    """Load the JSONL records written by ``train_stage.py``."""
    records: list[StepMetrics] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        payload = json.loads(line)
        records.append(
            StepMetrics(
                step=int(payload["step"]),
                weight=float(payload["weight"]),
                bias=float(payload["bias"]),
                mean_loss=float(payload["mean_loss"]),
                loss_a=float(payload["loss_a"]),
                loss_b=float(payload["loss_b"]),
                grad_weight=float(payload["grad_weight"]),
                grad_bias=float(payload["grad_bias"]),
            )
        )
    if not records:
        raise ValueError("metrics file is empty")
    return records


def render_architecture(metrics: list[StepMetrics], path: Path) -> None:
    """Draw the two-parameter model and the parameters trained in stage 1."""
    if not metrics:
        raise ValueError("metrics must not be empty")
    content: list[str] = [
        _text(CENTER_X, 42, "3.1 的两参数下一个 token 模型", size=24, weight="bold")
    ]

    top = 78.0
    height = _frame_height([19], [])
    baselines = _baselines(top, [19], [])
    content.extend(
        [
            _rect(CENTER_X - 130, top, 260, height),
            _text(CENTER_X, baselines[0], "输入 x（标量）", size=19),
        ]
    )

    content.append(_down_arrow(top + height))
    top += height + STAGE_ARROW
    sizes, gaps = [19, 24, 16], [37.0, 32.0]
    height = _frame_height(sizes, gaps)
    baselines = _baselines(top, sizes, gaps)
    content.extend(
        [
            _rect(CENTER_X - 280, top, 560, height),
            _text(CENTER_X, baselines[0], "分数", size=19, weight="bold"),
            (
                f'<text x="{CENTER_X:.1f}" y="{baselines[1]:.1f}" '
                f'font-family="{FONT}" font-size="24" fill="{INK}" '
                'text-anchor="middle">'
                f's = <tspan fill="{ORANGE}" font-weight="bold">w</tspan> · x + '
                f'<tspan fill="{ORANGE}" font-weight="bold">b</tspan></text>'
            ),
            _text(
                CENTER_X,
                baselines[2],
                "橙色 w、b：可训练参数（共 2 个）",
                size=16,
                fill=MUTED,
            ),
        ]
    )

    content.append(_down_arrow(top + height))
    top += height + STAGE_ARROW
    sizes, gaps = [19, 19, 16], [32.0, 28.0]
    height = _frame_height(sizes, gaps)
    baselines = _baselines(top, sizes, gaps)
    content.extend(
        [
            _rect(CENTER_X - 180, top, 360, height),
            _text(CENTER_X, baselines[0], "sigmoid", size=19, weight="bold"),
            _text(CENTER_X, baselines[1], "p(token 1) = σ(s)", size=19),
            _text(
                CENTER_X,
                baselines[2],
                "p(token 0) = 1 − p(token 1)",
                size=16,
                fill=MUTED,
            ),
        ]
    )

    content.append(_down_arrow(top + height))
    top += height + STAGE_ARROW
    sizes, gaps = [19, 20], [33.0]
    height = _frame_height(sizes, gaps)
    baselines = _baselines(top, sizes, gaps)
    content.extend(
        [
            _rect(CENTER_X - 210, top, 420, height),
            _text(CENTER_X, baselines[0], "交叉熵", size=19, weight="bold"),
            _text(CENTER_X, baselines[1], "L = −log p(target)", size=20),
        ]
    )

    content.append(_down_arrow(top + height))
    top += height + STAGE_ARROW
    height = _frame_height([19], [])
    baselines = _baselines(top, [19], [])
    content.extend(
        [
            _rect(CENTER_X - 130, top, 260, height, fill="#eff6ff", stroke=BLUE),
            _text(
                CENTER_X,
                baselines[0],
                "平均损失 L",
                size=19,
                fill=BLUE,
                weight="bold",
            ),
        ]
    )

    footer_baseline = top + height + STAGE_ARROW
    content.append(
        _text(
            CENTER_X,
            footer_baseline,
            "训练时只更新 w、b（共 2 个参数）",
            size=16,
            fill=MUTED,
        )
    )
    canvas_height = round(footer_baseline + TEXT_DESCENT * 16 + 23.0)
    path.write_text(_svg(860, canvas_height, content), encoding="utf-8")


def render_loss(metrics: list[StepMetrics], path: Path) -> None:
    """Draw the mean cross-entropy curve for the 50 stage-1 steps."""
    left, right, top, bottom = 110.0, 820.0, 84.0, 440.0
    max_step = max(record.step for record in metrics)
    min_loss = -0.12
    max_loss = 2.7
    ideal_loss = 0.006715
    plot_width = right - left
    plot_height = bottom - top
    center_x = (left + right) / 2

    def x_of(step: int) -> float:
        return left + plot_width * step / max_step

    def y_of(loss: float) -> float:
        return bottom - plot_height * (loss - min_loss) / (max_loss - min_loss)

    content: list[str] = [
        _text(center_x, 38, "两参数模型 50 步训练的平均交叉熵", size=24, weight="bold"),
        _text(
            110,
            66,
            "蓝线：平均交叉熵　橙虚线：理想解",
            size=15,
            fill=MUTED,
            anchor="start",
        ),
    ]
    for loss in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5):
        y = y_of(loss)
        content.append(_line(left, y, right, y, color="#e2e8f0", width=1.0))
        content.append(
            _text(left - 14, y + 5, f"{loss:.1f}", size=14, fill=MUTED, anchor="end")
        )
    for step in (0, 10, 20, 30, 40, 50):
        x = x_of(step)
        content.append(_line(x, top, x, bottom, color="#e2e8f0", width=1.0))
        content.append(_text(x, bottom + 26, str(step), size=14, fill=MUTED))
    content.extend(
        [
            _line(left, top, left, bottom, color=INK, width=1.5),
            _line(left, bottom, right, bottom, color=INK, width=1.5),
            f'<text x="26" y="262" transform="rotate(-90 26 262)" font-family="{FONT}" font-size="16" fill="{INK}" text-anchor="middle">平均交叉熵</text>',
            _text(465, 500, "训练步数", size=16, fill=INK),
        ]
    )

    points = " ".join(
        f"{x_of(record.step):.1f},{y_of(record.mean_loss):.1f}" for record in metrics
    )
    content.append(
        f'<polyline points="{points}" fill="none" stroke="{BLUE}" stroke-width="3" '
        'stroke-linejoin="round" stroke-linecap="round"/>'
    )
    ideal_y = y_of(ideal_loss)
    content.append(
        _line(left, ideal_y, right, ideal_y, color=ORANGE, width=1.5, dash="7 6")
    )
    content.append(
        _text(
            left + 8,
            ideal_y - 14,
            "理想解 0.0067",
            size=14,
            fill=ORANGE,
            anchor="start",
        )
    )

    initial = metrics[0]
    final = metrics[-1]
    content.extend(
        [
            _circle(x_of(initial.step), y_of(initial.mean_loss), 5, fill=BLUE),
            _text(
                x_of(0) + 14,
                y_of(initial.mean_loss) - 12,
                f"起点 {initial.mean_loss:.3f}",
                size=15,
                fill=BLUE,
                anchor="start",
            ),
            _circle(x_of(final.step), y_of(final.mean_loss), 5, fill=BLUE),
            _text(
                x_of(final.step) - 12,
                y_of(final.mean_loss) - 18,
                f"50 步 {final.mean_loss:.3f}",
                size=15,
                fill=BLUE,
                anchor="end",
            ),
        ]
    )
    path.write_text(_svg(900, 540, content), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, default=1)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    if args.stage != 1:
        raise NotImplementedError(
            f"TODO 3.{args.stage}: only stage 1 figures are implemented"
        )
    metrics = load_metrics(args.metrics)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    architecture = args.output_dir / "architecture-3.1.svg"
    loss = args.output_dir / "loss-3.1.svg"
    render_architecture(metrics, architecture)
    render_loss(metrics, loss)
    print(f"architecture: {architecture}")
    print(f"loss: {loss}")


if __name__ == "__main__":
    main()
