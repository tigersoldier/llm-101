"""Render the architecture and loss figures for one chapter 3 stage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

from llm101.stage1 import StepMetrics
from llm101.stage2 import Stage2Metrics

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PROJECT_ROOT.parents[1]
DEFAULT_METRICS = PROJECT_ROOT / "artifacts" / "stages" / "metrics-stage-1.jsonl"
DEFAULT_STAGE2_METRICS = PROJECT_ROOT / "artifacts" / "stages" / "metrics-stage-2.jsonl"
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


def load_stage2_metrics(path: Path) -> list[Stage2Metrics]:
    """Load the JSONL records written by the stage-2 trainer."""
    records: list[Stage2Metrics] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        payload = json.loads(line)
        records.append(
            Stage2Metrics(
                step=int(payload["step"]),
                mean_loss=float(payload["mean_loss"]),
                grad_norm=float(payload["grad_norm"]),
            )
        )
    if not records:
        raise ValueError("stage-2 metrics file is empty")
    return records


def render_architecture_stage2(metrics: list[Stage2Metrics], path: Path) -> None:
    """Draw the toy stack and mark the output layer as the only trained one."""
    if not metrics:
        raise ValueError("metrics must not be empty")
    content: list[str] = [
        _text(CENTER_X, 42, "3.2 的 toy stack：只训练输出层", size=24, weight="bold")
    ]

    top = 78.0
    height = _frame_height([19], [])
    baselines = _baselines(top, [19], [])
    content.extend(
        [
            _rect(CENTER_X - 160, top, 320, height),
            _text(CENTER_X, baselines[0], "最后一个 token id（7 对）", size=18),
        ]
    )

    content.append(_down_arrow(top + height))
    top += height + STAGE_ARROW
    sizes, gaps = [18, 16, 15], [30.0, 24.0]
    height = _frame_height(sizes, gaps)
    baselines = _baselines(top, sizes, gaps)
    content.extend(
        [
            _rect(CENTER_X - 200, top, 400, height),
            _text(CENTER_X, baselines[0], "Embedding", size=18, weight="bold"),
            _text(CENTER_X, baselines[1], "形状 [512, 16]", size=16),
            _text(CENTER_X, baselines[2], "冻结 · 8,192 参数", size=15, fill=MUTED),
        ]
    )

    content.append(_down_arrow(top + height))
    top += height + STAGE_ARROW
    sizes, gaps = [18, 16, 15], [30.0, 24.0]
    height = _frame_height(sizes, gaps)
    baselines = _baselines(top, sizes, gaps)
    content.extend(
        [
            _rect(CENTER_X - 200, top, 400, height),
            _text(CENTER_X, baselines[0], "Linear(16, 32)", size=18, weight="bold"),
            _text(CENTER_X, baselines[1], "输入 16 → 输出 32", size=16),
            _text(CENTER_X, baselines[2], "冻结 · 544 参数", size=15, fill=MUTED),
        ]
    )

    content.append(_down_arrow(top + height))
    top += height + STAGE_ARROW
    sizes, gaps = [18, 16, 15], [30.0, 24.0]
    height = _frame_height(sizes, gaps)
    baselines = _baselines(top, sizes, gaps)
    content.extend(
        [
            _rect(CENTER_X - 220, top, 440, height, fill="#eff6ff", stroke=BLUE),
            _text(
                CENTER_X,
                baselines[0],
                "Linear(32, 512)",
                size=18,
                fill=BLUE,
                weight="bold",
            ),
            _text(CENTER_X, baselines[1], "输入 32 → 输出 512", size=16, fill=BLUE),
            _text(
                CENTER_X,
                baselines[2],
                "可训练 · 16,896 参数",
                size=15,
                fill=BLUE,
                weight="bold",
            ),
        ]
    )

    content.append(_down_arrow(top + height))
    top += height + STAGE_ARROW
    height = _frame_height([18], [])
    baselines = _baselines(top, [18], [])
    content.extend(
        [
            _rect(CENTER_X - 150, top, 300, height),
            _text(CENTER_X, baselines[0], "logits：形状 [7, 512]", size=17),
        ]
    )

    footer = top + height + 34.0
    content.append(
        _text(
            CENTER_X,
            footer,
            "总参数 25,632 · 可训练 16,896 · 冻结 8,736",
            size=16,
            fill=MUTED,
        )
    )
    content.append(
        _text(
            CENTER_X,
            footer + 26,
            "输入只用最后一个 token；每个位置输出 512 个分数",
            size=15,
            fill=MUTED,
        )
    )
    canvas_height = round(footer + 26 + TEXT_DESCENT * 15 + 23.0)
    path.write_text(_svg(860, canvas_height, content), encoding="utf-8")


def render_loss_stage2(metrics: list[Stage2Metrics], path: Path) -> None:
    """Draw the mean cross-entropy curve for the 200 stage-2 steps."""
    left, right, top, bottom = 110.0, 820.0, 84.0, 440.0
    max_step = max(record.step for record in metrics)
    max_loss = 6.5
    plot_width = right - left
    plot_height = bottom - top
    center_x = (left + right) / 2

    def x_of(step: int) -> float:
        return left + plot_width * step / max_step

    def y_of(loss: float) -> float:
        return bottom - plot_height * loss / max_loss

    content: list[str] = [
        _text(
            center_x,
            38,
            "toy stack 输出层 200 步训练的平均交叉熵",
            size=24,
            weight="bold",
        ),
        _text(110, 66, "蓝线：平均交叉熵", size=15, fill=MUTED, anchor="start"),
    ]
    for loss in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0):
        y = y_of(loss)
        content.append(_line(left, y, right, y, color="#e2e8f0", width=1.0))
        content.append(
            _text(left - 14, y + 5, f"{loss:.0f}", size=14, fill=MUTED, anchor="end")
        )
    for step in (0, 50, 100, 150, 200):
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
                f"200 步 {final.mean_loss:.3f}",
                size=15,
                fill=BLUE,
                anchor="end",
            ),
        ]
    )
    path.write_text(_svg(900, 540, content), encoding="utf-8")


def render_gradient_slope(path: Path) -> None:
    """Draw f(x)=x^3, its tangent at x=1, and a central secant."""
    left, right, top, bottom = 100.0, 840.0, 80.0, 440.0
    x_min, x_max = 0.0, 2.0
    y_min, y_max = 0.0, 8.0
    plot_width = right - left
    plot_height = bottom - top

    def x_of(value: float) -> float:
        return left + plot_width * (value - x_min) / (x_max - x_min)

    def y_of(value: float) -> float:
        return bottom - plot_height * (value - y_min) / (y_max - y_min)

    content: list[str] = [
        _text(
            (left + right) / 2,
            38,
            "差商与切线：中心差分逼近导数",
            size=24,
            weight="bold",
        ),
        _text(
            left,
            64,
            "蓝：f(x)=x³　深色：x=1 的切线（斜率 3）　橙虚线：h=0.4 的割线",
            size=15,
            fill=MUTED,
            anchor="start",
        ),
    ]
    for value in (0, 2, 4, 6, 8):
        y = y_of(float(value))
        content.append(_line(left, y, right, y, color="#e2e8f0", width=1.0))
        content.append(
            _text(left - 14, y + 5, str(value), size=14, fill=MUTED, anchor="end")
        )
    for value in (0.0, 0.5, 1.0, 1.5, 2.0):
        x = x_of(value)
        content.append(_line(x, top, x, bottom, color="#e2e8f0", width=1.0))
        content.append(_text(x, bottom + 26, f"{value:g}", size=14, fill=MUTED))
    content.extend(
        [
            _line(left, top, left, bottom, color=INK, width=1.5),
            _line(left, bottom, right, bottom, color=INK, width=1.5),
            f'<text x="28" y="262" transform="rotate(-90 28 262)" font-family="{FONT}" font-size="16" fill="{INK}" text-anchor="middle">f(x)</text>',
            _text(470, 500, "x", size=16, fill=INK),
        ]
    )
    curve = " ".join(
        f"{x_of(index / 100 * 2.0):.1f},{y_of((index / 100 * 2.0) ** 3):.1f}"
        for index in range(101)
    )
    content.append(
        f'<polyline points="{curve}" fill="none" stroke="{BLUE}" stroke-width="3" '
        'stroke-linejoin="round" stroke-linecap="round"/>'
    )
    content.append(
        _line(x_of(0.7), y_of(0.1), x_of(1.6), y_of(2.8), color=INK, width=2.0)
    )
    content.append(
        _line(
            x_of(0.6),
            y_of(0.216),
            x_of(1.4),
            y_of(2.744),
            color=ORANGE,
            width=2.0,
            dash="7 6",
        )
    )
    for value in (0.6, 1.0, 1.4):
        y = value**3
        content.append(
            _circle(x_of(value), y_of(y), 4.5, fill=ORANGE if value != 1.0 else INK)
        )
    content.extend(
        [
            _text(
                x_of(1.55), y_of(2.9) - 10, "切线", size=15, fill=INK, anchor="start"
            ),
            _text(x_of(0.62), y_of(0.35), "割线", size=15, fill=ORANGE, anchor="start"),
            _text(x_of(1.0), y_of(1.0) - 14, "x=1", size=15, fill=INK, anchor="middle"),
        ]
    )
    path.write_text(_svg(900, 540, content), encoding="utf-8")


def render_chain_rule(path: Path) -> None:
    """Draw the forward and backward chains for (2x+1)^2 at x=1."""
    content: list[str] = [
        _text(450, 38, "链式法则：把每一段局部导数相乘", size=24, weight="bold"),
        _text(450, 64, "前向：x=1 → u=2x+1=3 → L=u²=9", size=16, fill=MUTED),
    ]
    boxes = [
        (90.0, 100.0, 150.0, 72.0, "x = 1", BLUE),
        (330.0, 100.0, 220.0, 72.0, "u = 2x+1 = 3", BLUE),
        (650.0, 100.0, 160.0, 72.0, "L = u² = 9", BLUE),
    ]
    for x, y, width, height, label, color in boxes:
        content.append(_rect(x, y, width, height, fill="#eff6ff", stroke=color))
        content.append(
            _text(x + width / 2, y + 44, label, size=18, fill=color, weight="bold")
        )
    content.extend(
        [
            _line(240, 136, 330, 136, color=BLUE, width=2.0, marker=True),
            _text(285, 124, "du/dx = 2", size=15, fill=ORANGE),
            _line(550, 136, 650, 136, color=BLUE, width=2.0, marker=True),
            _text(600, 124, "dL/du = 2u = 6", size=15, fill=ORANGE),
        ]
    )

    # Backward chain lives in its own band and runs right to left.
    back_boxes = [
        (90.0, 280.0, 160.0, 72.0, "dL/dx = 12", ORANGE),
        (350.0, 280.0, 190.0, 72.0, "dL/du = 6", ORANGE),
        (650.0, 280.0, 160.0, 72.0, "dL/dL = 1", ORANGE),
    ]
    for x, y, width, height, label, color in back_boxes:
        content.append(_rect(x, y, width, height, fill="#fff7ed", stroke=color))
        content.append(
            _text(x + width / 2, y + 44, label, size=18, fill=color, weight="bold")
        )
    content.extend(
        [
            _line(650, 316, 540, 316, color=ORANGE, width=2.0, marker=True),
            _text(595, 304, "× dL/du", size=15, fill=ORANGE),
            _line(350, 316, 250, 316, color=ORANGE, width=2.0, marker=True),
            _text(300, 304, "× du/dx", size=15, fill=ORANGE),
            _line(730, 172, 730, 280, color=ORANGE, width=1.5, dash="7 6", marker=True),
            _text(744, 230, "反向", size=15, fill=ORANGE, anchor="start"),
        ]
    )
    content.append(_text(450, 410, "dL/dx = 1 × 6 × 2 = 12", size=20, weight="bold"))
    content.append(
        _text(450, 440, "从输出往输入，乘每一段局部导数", size=15, fill=MUTED)
    )
    path.write_text(_svg(900, 480, content), encoding="utf-8")


def render_autograd_graph(path: Path) -> None:
    """Draw the tiny a,b -> c=a*b -> d=c+1 graph with reverse adjoints."""
    content: list[str] = [
        _text(450, 38, "自动微分：前向值 + 反向 adjoint", size=24, weight="bold"),
        _text(
            450, 64, "蓝色：前向值　橙色：从输出往回累积的 adjoint", size=15, fill=MUTED
        ),
    ]
    nodes = [
        (210.0, 100.0, 140.0, 72.0, "a = 2", "dL/da = 3 = b"),
        (550.0, 100.0, 140.0, 72.0, "b = 3", "dL/db = 2 = a"),
        (360.0, 240.0, 180.0, 72.0, "c = a·b = 6", "dL/dc = 1"),
        (360.0, 380.0, 180.0, 72.0, "d = c+1 = 7", "dL/dd = 1"),
    ]
    for x, y, width, height, label, adjoint in nodes:
        content.append(_rect(x, y, width, height, fill="#eff6ff", stroke=BLUE))
        content.append(
            _text(x + width / 2, y + 44, label, size=18, fill=BLUE, weight="bold")
        )
        content.append(
            _text(x + width + 12, y + 44, adjoint, size=14, fill=ORANGE, anchor="start")
        )
    content.extend(
        [
            _line(280, 172, 450, 240, color=BLUE, width=2.0, marker=True),
            _line(620, 172, 450, 240, color=BLUE, width=2.0, marker=True),
            _line(450, 312, 450, 380, color=BLUE, width=2.0, marker=True),
            _text(380, 212, "×", size=18, fill=MUTED),
            _text(475, 350, "+1", size=16, fill=MUTED, anchor="start"),
        ]
    )
    content.append(
        _text(450, 492, "反向：dL/da = b = 3，dL/db = a = 2", size=16, fill=ORANGE)
    )
    path.write_text(_svg(900, 540, content), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, default=1)
    parser.add_argument("--metrics", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.metrics or (
        DEFAULT_METRICS if args.stage == 1 else DEFAULT_STAGE2_METRICS
    )
    if args.stage == 1:
        metrics = load_metrics(metrics_path)
        architecture = args.output_dir / "architecture-3.1.svg"
        loss = args.output_dir / "loss-3.1.svg"
        render_architecture(metrics, architecture)
        render_loss(metrics, loss)
    elif args.stage == 2:
        metrics2 = load_stage2_metrics(metrics_path)
        architecture = args.output_dir / "architecture-3.2.svg"
        loss = args.output_dir / "loss-3.2.svg"
        render_architecture_stage2(metrics2, architecture)
        render_loss_stage2(metrics2, loss)
        render_gradient_slope(args.output_dir / "02-gradient-slope.svg")
        render_chain_rule(args.output_dir / "03-chain-rule.svg")
        render_autograd_graph(args.output_dir / "04-autograd-graph.svg")
    else:
        raise NotImplementedError(
            f"TODO 3.{args.stage}: only stage 1/2 figures are implemented"
        )
    print(f"architecture: {architecture}")
    print(f"loss: {loss}")


if __name__ == "__main__":
    main()
