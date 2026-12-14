"""Render the architecture and loss figures for one chapter 3 stage."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable
from pathlib import Path
from xml.sax.saxutils import escape

from llm101.loss_report import MODEL_CONFIG, build_report
from llm101.stage2 import Stage2Metrics

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PROJECT_ROOT.parents[1]
DEFAULT_STAGE2_METRICS = PROJECT_ROOT / "artifacts" / "stages" / "metrics-stage-2.jsonl"
DEFAULT_STAGE3_METRICS = PROJECT_ROOT / "artifacts" / "stages" / "metrics-stage-3.jsonl"
DEFAULT_STAGE4_METRICS = PROJECT_ROOT / "artifacts" / "stages" / "metrics-stage-4.jsonl"
DEFAULT_STAGE5_METRICS = PROJECT_ROOT / "artifacts" / "stages" / "metrics-stage-5.jsonl"
DEFAULT_STAGE6_METRICS = PROJECT_ROOT / "artifacts" / "stages" / "metrics-stage-6.jsonl"
DEFAULT_STAGE7_METRICS = PROJECT_ROOT / "artifacts" / "stages" / "metrics-stage-7.jsonl"
DEFAULT_STAGE8_METRICS = PROJECT_ROOT / "artifacts" / "stages" / "metrics-stage-8.jsonl"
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
    marker_color: str = MUTED,
) -> str:
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    if marker_color == ORANGE:
        marker_id = "arrow-orange"
    elif marker_color == BLUE:
        marker_id = "arrow-blue"
    else:
        marker_id = "arrow"
    marker_attr = f' marker-end="url(#{marker_id})"' if marker else ""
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
    orange_marker = ""
    if any("arrow-orange" in item for item in content):
        orange_marker = (
            '<marker id="arrow-orange" markerWidth="10" markerHeight="8" refX="9" '
            'refY="4" orient="auto"><path d="M0,0 L10,4 L0,8 z" '
            'fill="#ea580c"/></marker>'
        )
    blue_marker = ""
    if any("arrow-blue" in item for item in content):
        blue_marker = (
            '<marker id="arrow-blue" markerWidth="10" markerHeight="8" refX="9" '
            'refY="4" orient="auto"><path d="M0,0 L10,4 L0,8 z" '
            'fill="#2563eb"/></marker>'
        )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img">\n'
        '<defs><marker id="arrow" markerWidth="10" markerHeight="8" refX="9" '
        'refY="4" orient="auto"><path d="M0,0 L10,4 L0,8 z" fill="#64748b"/></marker>'
        + orange_marker
        + blue_marker
        + "</defs>\n"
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


def _down_arrow(y: float, x: float = CENTER_X) -> str:
    """Return the vertical stage arrow that starts at ``y``."""
    return _line(x, y, x, y + STAGE_ARROW, marker=True)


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


def render_architecture_stage2(
    metrics: list[Stage2Metrics],
    path: Path,
    *,
    stage: int = 2,
    all_trainable: bool = False,
) -> None:
    """Draw the toy stack and mark which layers are trained."""
    if not metrics:
        raise ValueError("metrics must not be empty")
    if stage == 2:
        title = "3.2 的 toy stack：只训练输出层"
    elif stage == 3:
        title = "3.3 的 toy stack：用 Parameter 包装，仍只训练输出层"
    elif stage == 4:
        title = "3.4 的 toy stack：三组参数全部可训练"
    elif stage == 5:
        title = "3.5 的 toy stack：插入 LayerNorm，全部参数可训练"
    elif stage == 6:
        title = "3.6 的 toy stack：插入 LayerNorm 和 GELU，全部参数可训练"
    elif stage == 7:
        title = "3.7 的 toy stack：稳定 CE，全部参数可训练"
    else:
        title = "3.8 的 toy stack：最终训练，全部参数可训练"
    content: list[str] = [_text(CENTER_X, 42, title, size=24, weight="bold")]

    top = 78.0
    height = _frame_height([19], [])
    baselines = _baselines(top, [19], [])
    content.extend(
        [
            _rect(CENTER_X - 180, top, 360, height),
            _text(CENTER_X, baselines[0], "最后一个 token id（7 对）", size=18),
        ]
    )

    content.append(_down_arrow(top + height))
    top += height + STAGE_ARROW
    sizes, gaps = [18, 16, 15], [30.0, 24.0]
    height = _frame_height(sizes, gaps)
    baselines = _baselines(top, sizes, gaps)
    embedding_color = BLUE if all_trainable else INK
    embedding_status = "可训练" if all_trainable else "冻结"
    content.extend(
        [
            _rect(
                CENTER_X - 280,
                top,
                560,
                height,
                fill="#eff6ff" if all_trainable else PANEL,
                stroke=BLUE if all_trainable else BORDER,
            ),
            _text(
                CENTER_X,
                baselines[0],
                "Embedding",
                size=18,
                fill=embedding_color,
                weight="bold",
            ),
            _text(
                CENTER_X,
                baselines[1],
                "形状 [512, 16]",
                size=16,
                fill=embedding_color,
            ),
            _text(
                CENTER_X,
                baselines[2],
                f"{embedding_status} · 8,192 参数",
                size=15,
                fill=BLUE if all_trainable else MUTED,
                weight="bold" if all_trainable else "normal",
            ),
        ]
    )

    if stage in (5, 6, 7, 8):
        content.append(_down_arrow(top + height))
        top += height + STAGE_ARROW
        sizes, gaps = [18, 16, 15], [30.0, 24.0]
        height = _frame_height(sizes, gaps)
        baselines = _baselines(top, sizes, gaps)
        content.extend(
            [
                _rect(CENTER_X - 280, top, 560, height, fill="#eff6ff", stroke=BLUE),
                _text(
                    CENTER_X,
                    baselines[0],
                    "LayerNorm(16)",
                    size=18,
                    fill=BLUE,
                    weight="bold",
                ),
                _text(CENTER_X, baselines[1], "输入 [7, 16]", size=16, fill=BLUE),
                _text(
                    CENTER_X,
                    baselines[2],
                    "可训练 · 32 参数",
                    size=15,
                    fill=BLUE,
                    weight="bold",
                ),
            ]
        )

    content.append(_down_arrow(top + height))
    top += height + STAGE_ARROW
    sizes, gaps = [18, 16, 15], [30.0, 24.0]
    height = _frame_height(sizes, gaps)
    baselines = _baselines(top, sizes, gaps)
    hidden_color = BLUE if all_trainable else INK
    hidden_status = "可训练" if all_trainable else "冻结"
    content.extend(
        [
            _rect(
                CENTER_X - 280,
                top,
                560,
                height,
                fill="#eff6ff" if all_trainable else PANEL,
                stroke=BLUE if all_trainable else BORDER,
            ),
            _text(
                CENTER_X,
                baselines[0],
                "Linear(16, 32)",
                size=18,
                fill=hidden_color,
                weight="bold",
            ),
            _text(
                CENTER_X,
                baselines[1],
                "输入 16 → 输出 32",
                size=16,
                fill=hidden_color,
            ),
            _text(
                CENTER_X,
                baselines[2],
                f"{hidden_status} · 544 参数",
                size=15,
                fill=BLUE if all_trainable else MUTED,
                weight="bold" if all_trainable else "normal",
            ),
        ]
    )

    if stage in (6, 7, 8):
        content.append(_down_arrow(top + height))
        top += height + STAGE_ARROW
        sizes, gaps = [18, 16, 15], [30.0, 24.0]
        height = _frame_height(sizes, gaps)
        baselines = _baselines(top, sizes, gaps)
        content.extend(
            [
                _rect(CENTER_X - 280, top, 560, height, fill="#eff6ff", stroke=BLUE),
                _text(
                    CENTER_X, baselines[0], "GELU", size=18, fill=BLUE, weight="bold"
                ),
                _text(CENTER_X, baselines[1], "逐元素激活", size=16, fill=BLUE),
                _text(CENTER_X, baselines[2], "无参数 · 形状不变", size=15, fill=BLUE),
            ]
        )

    content.append(_down_arrow(top + height))
    top += height + STAGE_ARROW
    sizes, gaps = [18, 16, 15], [30.0, 24.0]
    height = _frame_height(sizes, gaps)
    baselines = _baselines(top, sizes, gaps)
    content.extend(
        [
            _rect(CENTER_X - 280, top, 560, height, fill="#eff6ff", stroke=BLUE),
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
            _rect(CENTER_X - 180, top, 360, height),
            _text(CENTER_X, baselines[0], "logits：形状 [7, 512]", size=17),
        ]
    )

    footer = top + height + 34.0
    if stage in (5, 6, 7, 8):
        footer_text = "总参数 25,664 · 可训练 25,664 · 冻结 0"
    elif all_trainable:
        footer_text = "总参数 25,632 · 可训练 25,632 · 冻结 0"
    else:
        footer_text = "总参数 25,632 · 可训练 16,896 · 冻结 8,736"
    content.append(_text(CENTER_X, footer, footer_text, size=16, fill=MUTED))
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


def render_loss_stage2(
    metrics: list[Stage2Metrics],
    path: Path,
    *,
    stage: int = 2,
    max_loss: float = 6.5,
    all_trainable: bool = False,
    steps: int | None = None,
    compare_metrics: list[Stage2Metrics] | None = None,
) -> None:
    """Draw the mean cross-entropy curve for a stage run."""
    left, right, top, bottom = 110.0, 820.0, 84.0, 440.0
    max_step = steps or max(record.step for record in metrics)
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
            (
                f"stage {stage} 全部参数 {max_step} 步训练的平均交叉熵"
                if all_trainable
                else f"stage {stage} 输出层 {max_step} 步训练的平均交叉熵"
            ),
            size=24,
            weight="bold",
        ),
        _text(
            820,
            68,
            (
                f"蓝线：stage {stage}（{max_step} 步） · 前 200 步同 stage {stage - 1}"
                if compare_metrics
                else "蓝线：平均交叉熵"
            ),
            size=15,
            fill=MUTED,
            anchor="end",
        ),
    ]
    for loss in range(int(max_loss) + 1):
        y = y_of(loss)
        content.append(_line(left, y, right, y, color="#e2e8f0", width=1.0))
        content.append(
            _text(left - 14, y + 5, f"{loss:.0f}", size=14, fill=MUTED, anchor="end")
        )
    for step in (round(max_step * index / 4) for index in range(5)):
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
                y_of(initial.mean_loss) - 18,
                f"起点 {initial.mean_loss:.3f}",
                size=15,
                fill=BLUE,
                anchor="start",
            ),
            _circle(x_of(final.step), y_of(final.mean_loss), 5, fill=BLUE),
            _text(
                x_of(final.step) - 12,
                (
                    y_of(final.mean_loss) - 18
                    if final.mean_loss < 0.5
                    else y_of(final.mean_loss) + 38
                ),
                f"{max_step} 步 {final.mean_loss:.3f}",
                size=15,
                fill=BLUE,
                anchor="end",
            ),
        ]
    )
    path.write_text(_svg(900, 540, content), encoding="utf-8")


def render_gradient_check(path: Path) -> None:
    """Draw the two-path gradient check: numeric and analytic."""
    content: list[str] = [
        _text(430, 36, "梯度检查：解析梯度与数值梯度对照", size=24, weight="bold"),
        _text(
            430,
            64,
            "橙色：数值差分路径；蓝色：解析梯度路径；灰色：共享节点",
            size=15,
            fill=MUTED,
        ),
        _text(
            430,
            88,
            "一次只扰动一个标量；float64；h=1e-6",
            size=15,
            fill=MUTED,
        ),
    ]

    def box(
        x: float,
        y: float,
        width: float,
        height: float,
        title: str,
        lines: tuple[str, ...],
        *,
        color: str = BLUE,
        fill: str = "#eff6ff",
    ) -> None:
        content.append(_rect(x, y, width, height, fill=fill, stroke=color))
        content.append(
            _text(x + width / 2, y + 27, title, size=17, fill=color, weight="bold")
        )
        for index, line in enumerate(lines):
            content.append(
                _text(x + width / 2, y + 51 + index * 22, line, size=14, fill=color)
            )

    box(
        250,
        112,
        360,
        66,
        "参数 θ",
        ("取一个标量；其余元素不变",),
        color=MUTED,
        fill=PANEL,
    )
    # Split the parameter into the two independent paths.
    content.extend(
        [
            _line(430, 178, 430, 194, color=MUTED),
            _line(250, 194, 610, 194, color=MUTED),
            _line(250, 194, 250, 218, color=ORANGE, marker=True, marker_color=ORANGE),
            _line(610, 194, 610, 218, color=BLUE, marker=True),
        ]
    )

    box(
        120,
        218,
        260,
        110,
        "数值路径",
        ("参数上下扰动 h", "重算两次 loss", "中心差分得到数值梯度"),
        color=ORANGE,
        fill="#fff7ed",
    )
    box(
        480,
        218,
        260,
        110,
        "解析路径",
        ("真实前向 + backward", "同一个参数", "得到解析梯度"),
        color=BLUE,
    )

    content.extend(
        [
            _line(250, 328, 250, 370, color=ORANGE, marker=True, marker_color=ORANGE),
            _line(610, 328, 610, 370, color=BLUE, marker=True),
        ]
    )
    box(
        120,
        370,
        260,
        88,
        "数值梯度",
        ("来自两个标量损失", "对每个采样元素单独计算"),
        color=ORANGE,
        fill="#fff7ed",
    )
    box(
        480,
        370,
        260,
        88,
        "解析梯度",
        ("来自 backward", "与反向传播同一路"),
        color=BLUE,
    )

    # Both paths meet at one junction on the comparison's input edge.
    content.extend(
        [
            _line(250, 458, 250, 500, color=ORANGE),
            _line(610, 458, 610, 500, color=BLUE),
            _line(250, 500, 610, 500, color=MUTED),
            _line(430, 500, 430, 542, color=MUTED, marker=True),
        ]
    )
    box(
        190,
        542,
        480,
        88,
        "比较",
        ("误差在容差内则通过", "失败时回到对应层的反向检查"),
        color=MUTED,
        fill=PANEL,
    )
    content.append(
        _text(
            430,
            684,
            "每个参数张量只抽查少量元素；逐元素全查成本太高",
            size=14,
            fill=MUTED,
        )
    )
    path.write_text(_svg(860, 714, content), encoding="utf-8")


def render_parameter(path: Path) -> None:
    """Draw the Parameter value/grad container and its two operations."""
    content: list[str] = [
        _text(280, 34, "Parameter：value 和 grad 一起保存", size=22, weight="bold"),
        _text(280, 60, "value 是参数值；grad 是同形状的梯度缓冲", size=15, fill=MUTED),
        _text(145, 96, "value [2, 2]", size=16, fill=BLUE, weight="bold"),
        _text(415, 96, "grad [2, 2]", size=16, fill=ORANGE, weight="bold"),
    ]
    content.append(
        _matrix_cells(
            81,
            108,
            [["1", "2"], ["3", "4"]],
            cell_width=64,
            cell_height=52,
            fill="#eff6ff",
            stroke=BLUE,
            text_fill=BLUE,
            size=18,
        )
    )
    content.append(
        _matrix_cells(
            351,
            108,
            [["0", "0"], ["0", "0"]],
            cell_width=64,
            cell_height=52,
            fill="#fff7ed",
            stroke=ORANGE,
            text_fill=ORANGE,
            size=18,
        )
    )
    content.extend(
        [
            _text(280, 145, "同形状", size=14, fill=MUTED),
            _line(209, 160, 351, 160, color=MUTED, width=1.5, marker=True),
            _text(415, 262, "zero_grad() 把 grad 清零", size=14, fill=ORANGE),
            _text(280, 304, "反向传播：grad += 本轮的 ∂L/∂value", size=16, fill=ORANGE),
            _text(
                280,
                334,
                "每轮反传前先 zero_grad()，再累加多条路径的梯度",
                size=14,
                fill=MUTED,
            ),
            _text(280, 358, "value 本身不被 zero_grad() 修改", size=14, fill=MUTED),
        ]
    )
    path.write_text(_svg(560, 382, content), encoding="utf-8")


def render_linear_backward(path: Path) -> None:
    """Draw the three backward paths of a Linear layer."""
    content: list[str] = [
        _text(380, 32, "Linear 反向：dX、dW、db 三条路径", size=22, weight="bold"),
        _text(380, 58, "前向 Y = XW + b；反向从 dY 出发", size=15, fill=MUTED),
        _text(107, 80, "前向", size=14, fill=BLUE, weight="bold"),
        _text(532, 80, "输出", size=14, fill=BLUE, weight="bold"),
    ]

    def box(
        x: float,
        y: float,
        width: float,
        height: float,
        title: str,
        subtitle: str,
        color: str,
        fill: str,
    ) -> None:
        content.extend(
            [
                _rect(x, y, width, height, fill=fill, stroke=color),
                _text(x + width / 2, y + 27, title, size=18, fill=color, weight="bold"),
                _text(x + width / 2, y + 49, subtitle, size=14, fill=color),
            ]
        )

    box(45, 95, 125, 62, "X [2,2]", "输入", BLUE, "#eff6ff")
    box(225, 95, 125, 62, "W [2,3]", "权重", BLUE, "#eff6ff")
    box(470, 95, 125, 62, "Y [2,3]", "前向输出", BLUE, "#eff6ff")
    content.extend(
        [
            _line(170, 126, 225, 126, color=BLUE, marker=True),
            _line(350, 126, 470, 126, color=BLUE, marker=True),
            _rect(225, 174, 125, 40, fill="#f8fafc"),
            _text(287, 200, "b [3]", size=16),
            _line(350, 194, 484, 157, color=BLUE, dash="5 5", marker=True),
            _text(407, 210, "+ b", size=14, fill=MUTED),
        ]
    )

    box(315, 235, 130, 62, "dY [2,3]", "上游梯度", ORANGE, "#fff7ed")
    content.append(
        _line(330, 297, 150, 392, color=ORANGE, marker=True, marker_color=ORANGE)
    )
    content.append(
        _line(380, 297, 380, 392, color=ORANGE, marker=True, marker_color=ORANGE)
    )
    content.append(
        _line(430, 297, 610, 392, color=ORANGE, marker=True, marker_color=ORANGE)
    )

    box(57.5, 392, 185, 70, "dX [2,2]", "dY Wᵀ", ORANGE, "#fff7ed")
    box(287.5, 392, 185, 70, "dW [2,3]", "Xᵀ dY", ORANGE, "#fff7ed")
    box(517.5, 392, 185, 70, "db [3]", "Σ dY", ORANGE, "#fff7ed")
    content.extend(
        [
            _text(
                380,
                490,
                "X、W、b 来自前向缓存；dW/db 累加到 Parameter.grad",
                size=14,
                fill=MUTED,
            ),
        ]
    )
    path.write_text(_svg(760, 515, content), encoding="utf-8")


def render_embedding_scatter(path: Path) -> None:
    """Draw repeated-id scatter-add into the embedding gradient table."""
    content: list[str] = [
        _text(380, 32, "Embedding 反向：重复 id 的梯度相加", size=22, weight="bold"),
        _text(380, 58, "ids [1, 2, 1]；三个 dY 行散射到两行梯度", size=15, fill=MUTED),
        _text(140, 82, "位置与 dY", size=14, fill=ORANGE, weight="bold"),
        _text(
            565, 82, "weight.grad（C=2 特征列）", size=13, fill=ORANGE, weight="bold"
        ),
    ]
    positions = [
        ("pos 0 · id 1", "dY [1, 2]"),
        ("pos 1 · id 2", "dY [3, 4]"),
        ("pos 2 · id 1", "dY [5, 6]"),
    ]
    for index, (label, vector) in enumerate(positions):
        y = 98 + index * 52
        content.extend(
            [
                _rect(55, y, 190, 42, fill="#fff7ed", stroke=ORANGE),
                _text(150, y + 18, label, size=13, fill=ORANGE),
                _text(150, y + 34, vector, size=13, fill=ORANGE),
            ]
        )
    row_values = [
        ("row 0", "[0, 0]"),
        ("row 1", "[6, 8]"),
        ("row 2", "[3, 4]"),
        ("row 3", "[0, 0]"),
        ("row 4", "[0, 0]"),
    ]
    row_top = 98.0
    row_height = 38.0
    content.append(_rect(440, row_top, 250, row_height * 5, fill=PANEL, stroke=BORDER))
    for index, (label, vector) in enumerate(row_values):
        y = row_top + index * row_height
        highlighted = label in {"row 1", "row 2"}
        if highlighted:
            content.append(
                _rect(
                    440,
                    y,
                    250,
                    row_height,
                    fill="#fff7ed" if label == "row 1" else "#eff6ff",
                    stroke="none",
                )
            )
        first, second = vector[1:-1].split(",")
        text_color = BLUE if label == "row 2" else ORANGE if highlighted else MUTED
        content.extend(
            [
                _line(440, y, 690, y, color=BORDER, width=1.0),
                _text(485, y + 24, label, size=14, fill=text_color),
                _text(570, y + 24, first.strip(), size=14, fill=text_color),
                _text(650, y + 24, second.strip(), size=14, fill=text_color),
            ]
        )
    content.extend(
        [
            _line(
                440,
                row_top + row_height * 5,
                690,
                row_top + row_height * 5,
                color=BORDER,
                width=1.0,
            ),
            _line(530, row_top, 530, row_top + row_height * 5, color=BORDER, width=1.0),
            _line(610, row_top, 610, row_top + row_height * 5, color=BORDER, width=1.0),
        ]
    )
    for tail_y, head_y, color in ((119, 155, ORANGE), (171, 193, BLUE)):
        content.append(
            _line(
                245,
                tail_y,
                440,
                head_y,
                color=color,
                marker=True,
                marker_color=color,
            )
        )
    content.append('<circle cx="357.7" cy="183.7" r="5" fill="#ffffff"/>')
    content.append(
        _line(245, 223, 440, 155, color=ORANGE, marker=True, marker_color=ORANGE)
    )
    content.extend(
        [
            _text(
                380,
                322,
                "row 1 收到 pos 0 和 pos 2 两份，所以是 [6, 8]",
                size=14,
                fill=ORANGE,
            ),
            _text(
                380,
                382,
                "未出现的 row 0/3/4 保持 0；没有 dX，backward 返回 None",
                size=14,
                fill=MUTED,
            ),
        ]
    )
    path.write_text(_svg(760, 405, content), encoding="utf-8")


def render_layer_norm_backward(path: Path) -> None:
    """Draw LayerNorm's forward chain and its three backward corrections."""
    content: list[str] = [
        _text(380, 30, "LayerNorm 反向：均值和方差也要修正", size=22, weight="bold"),
        _text(
            380,
            54,
            "前向按最后一维（C=16）归一化；反向要算三个梯度",
            size=14,
            fill=MUTED,
        ),
    ]

    def box(
        x: float,
        y: float,
        width: float,
        height: float,
        title: str,
        subtitle: str,
        color: str,
        fill: str,
    ) -> None:
        content.extend(
            [
                _rect(x, y, width, height, fill=fill, stroke=color),
                _text(x + width / 2, y + 23, title, size=15, fill=color, weight="bold"),
                _text(x + width / 2, y + 43, subtitle, size=12, fill=color),
            ]
        )

    box(25, 88, 105, 58, "x [B,T,C]", "输入", BLUE, "#eff6ff")
    box(145, 88, 90, 58, "− mean", "μ：最后一维", BLUE, "#eff6ff")
    box(250, 88, 90, 58, "÷ std", "s=√(σ²+ε)", BLUE, "#eff6ff")
    box(355, 88, 70, 58, "x̂", "标准化", BLUE, "#eff6ff")
    box(440, 88, 155, 58, "× gain + bias", "逐特征缩放平移", BLUE, "#eff6ff")
    box(610, 88, 70, 58, "y", "输出", BLUE, "#eff6ff")
    for x in (130, 235, 340, 425, 595):
        content.append(_line(x, 117, x + 15, 117, color=BLUE, marker=True))

    box(315, 205, 130, 58, "dY", "上游梯度", ORANGE, "#fff7ed")
    for x, width, title, subtitle in (
        (57.5, 185, "dγ [C]", "Σ dY·x̂"),
        (287.5, 185, "dβ [C]", "Σ dY"),
    ):
        content.extend(
            [
                _rect(x, 322, width, 116, fill="#fff7ed", stroke=ORANGE),
                _text(x + width / 2, 366, title, size=15, fill=ORANGE, weight="bold"),
                _text(x + width / 2, 386, subtitle, size=12, fill=ORANGE),
                _text(x + width / 2, 406, "前导位置求和", size=11, fill=ORANGE),
            ]
        )
    content.extend(
        [
            _rect(495, 322, 230, 116, fill="#fff7ed", stroke=ORANGE),
            _text(610, 360, "dX [B,T,C]", size=15, fill=ORANGE, weight="bold"),
            _text(610, 380, "dX̂=dY·gain，再减修正项", size=12, fill=ORANGE),
            _text(610, 396, "(1/s)(dX̂ − mean(dX̂)", size=12, fill=ORANGE),
            _text(610, 412, "− x̂·mean(dX̂·x̂))", size=12, fill=ORANGE),
        ]
    )
    content.append(
        _line(330, 263, 150, 322, color=ORANGE, marker=True, marker_color=ORANGE)
    )
    content.append(
        _line(380, 263, 380, 322, color=ORANGE, marker=True, marker_color=ORANGE)
    )
    content.append(
        _line(430, 263, 610, 322, color=ORANGE, marker=True, marker_color=ORANGE)
    )
    content.extend(
        [
            _text(
                380,
                455,
                "mean 都在最后一维（C）上做；dγ/dβ 归约 B×T 个位置",
                size=13,
                fill=MUTED,
            ),
            _text(
                380,
                480,
                "ε 放在方差里，常量输入也不会除以 0；反传后清空缓存",
                size=13,
                fill=MUTED,
            ),
        ]
    )
    path.write_text(_svg(760, 520, content), encoding="utf-8")


def render_gelu_curve(path: Path, *, exact: bool) -> None:
    """Draw the exact GELU or its tanh approximation on [-4, 4]."""
    left, right, top, bottom = 55.0, 500.0, 72.0, 300.0
    x_min, x_max = -4.0, 4.0
    y_min, y_max = -0.5, 4.3
    width = right - left
    height = bottom - top

    def x_of(value: float) -> float:
        return left + width * (value - x_min) / (x_max - x_min)

    def y_of(value: float) -> float:
        return bottom - height * (value - y_min) / (y_max - y_min)

    def gelu(value: float) -> float:
        if exact:
            return 0.5 * value * (1.0 + math.erf(value / math.sqrt(2.0)))
        inner = math.sqrt(2.0 / math.pi) * (value + 0.044715 * value**3)
        return 0.5 * value * (1.0 + math.tanh(inner))

    title = "GELU：精确 erf 式" if exact else "GELU：tanh 近似"
    subtitle = "0.5x(1+erf(x/√2))" if exact else "0.5x(1+tanh(√(2/π)(x+0.044715x³)))"
    content: list[str] = [
        _text(280, 30, title, size=21, weight="bold"),
        _text(280, 54, subtitle, size=14, fill=MUTED),
    ]
    for value in (-4, -2, 0, 2, 4):
        x = x_of(float(value))
        content.append(_line(x, top, x, bottom, color="#e2e8f0", width=1.0))
        content.append(_text(x, bottom + 22, str(value), size=13, fill=MUTED))
    for value in (0, 1, 2, 3, 4):
        y = y_of(float(value))
        content.append(_line(left, y, right, y, color="#e2e8f0", width=1.0))
        content.append(
            _text(left - 10, y + 4, str(value), size=13, fill=MUTED, anchor="end")
        )
    content.extend(
        [
            _line(left, top, left, bottom, color=INK, width=1.4),
            _line(left, bottom, right, bottom, color=INK, width=1.4),
            _text(278, 340, "x", size=15, fill=INK),
            f'<text x="20" y="190" transform="rotate(-90 20 190)" font-family="{FONT}" font-size="15" fill="{INK}" text-anchor="middle">GELU(x)</text>',
        ]
    )
    points = " ".join(
        f"{x_of(x_min + (x_max - x_min) * index / 160):.1f},{y_of(gelu(x_min + (x_max - x_min) * index / 160)):.1f}"
        for index in range(161)
    )
    content.append(
        f'<polyline points="{points}" fill="none" stroke="{BLUE}" stroke-width="3" '
        'stroke-linejoin="round" stroke-linecap="round"/>'
    )
    content.append(_circle(x_of(0), y_of(0), 4, fill=ORANGE))
    content.append(_text(280, 370, "橙色点：x=0，GELU(0)=0", size=13, fill=MUTED))
    path.write_text(_svg(560, 390, content), encoding="utf-8")


def render_gelu_phi_erf(path: Path) -> None:
    """Draw erf, Phi, phi and exact GELU as four stacked panels."""
    content: list[str] = [
        _text(280, 30, "erf、Φ、φ 与 GELU 的函数图", size=22, weight="bold"),
        _text(280, 54, "erf(z) → Φ(x)；φ=Φ′；GELU(x)=xΦ(x)", size=13, fill=MUTED),
    ]

    def panel(
        *,
        top: float,
        bottom: float,
        y_min: float,
        y_max: float,
        y_ticks: tuple[float, ...],
        function: Callable[[float], float],
        title: str,
        y_label: str,
        x_label: str,
    ) -> None:
        left, right = 58.0, 510.0
        width = right - left
        height = bottom - top
        x_min, x_max = -4.0, 4.0

        def x_of(value: float) -> float:
            return left + width * (value - x_min) / (x_max - x_min)

        def y_of(value: float) -> float:
            return bottom - height * (value - y_min) / (y_max - y_min)

        content.append(_text(280, top - 12, title, size=16, weight="bold"))
        for value in (-4, -2, 0, 2, 4):
            x = x_of(float(value))
            content.append(_line(x, top, x, bottom, color="#e2e8f0", width=1.0))
            content.append(_text(x, bottom + 20, str(value), size=12, fill=MUTED))
        for value in y_ticks:
            y = y_of(value)
            content.append(_line(left, y, right, y, color="#e2e8f0", width=1.0))
            content.append(
                _text(left - 8, y + 4, f"{value:g}", size=12, fill=MUTED, anchor="end")
            )
        content.extend(
            [
                _line(left, top, left, bottom, color=INK, width=1.2),
                _line(left, bottom, right, bottom, color=INK, width=1.2),
                _text(280, bottom + 38, x_label, size=13, fill=INK),
                f'<text x="18" y="{(top + bottom) / 2:.1f}" transform="rotate(-90 18 {(top + bottom) / 2:.1f})" font-family="{FONT}" font-size="13" fill="{INK}" text-anchor="middle">{y_label}</text>',
            ]
        )
        points = " ".join(
            f"{x_of(x_min + (x_max - x_min) * index / 160):.1f},{y_of(function(x_min + (x_max - x_min) * index / 160)):.1f}"
            for index in range(161)
        )
        content.append(
            f'<polyline points="{points}" fill="none" stroke="{BLUE}" stroke-width="2.6" '
            'stroke-linejoin="round" stroke-linecap="round"/>'
        )
        content.append(_circle(x_of(0), y_of(function(0)), 3.5, fill=ORANGE))

    panel(
        top=90,
        bottom=230,
        y_min=-1.1,
        y_max=1.1,
        y_ticks=(-1, 0, 1),
        function=lambda z: math.erf(z),
        title="erf(z)",
        y_label="erf(z)",
        x_label="z",
    )
    panel(
        top=312,
        bottom=452,
        y_min=-0.1,
        y_max=1.1,
        y_ticks=(0, 0.5, 1),
        function=lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0))),
        title="Φ(x)：标准正态 CDF",
        y_label="Φ(x)",
        x_label="x",
    )
    panel(
        top=534,
        bottom=674,
        y_min=-0.02,
        y_max=0.45,
        y_ticks=(0, 0.2, 0.4),
        function=lambda x: math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi),
        title="φ(x)：标准正态 PDF",
        y_label="φ(x)",
        x_label="x",
    )
    panel(
        top=756,
        bottom=936,
        y_min=-0.5,
        y_max=4.2,
        y_ticks=(0, 1, 2, 3, 4),
        function=lambda x: 0.5 * x * (1.0 + math.erf(x / math.sqrt(2.0))),
        title="GELU(x)=xΦ(x)",
        y_label="GELU(x)",
        x_label="x",
    )
    content.append(
        _text(
            280,
            1000,
            "四个面板使用相同的横轴范围；橙色点都在自变量 0 处",
            size=12,
            fill=MUTED,
        )
    )
    path.write_text(_svg(560, 1020, content), encoding="utf-8")


def render_gelu_derivative(path: Path) -> None:
    """Draw exact GELU and its derivative on [-3, 3]."""
    left, right, top, bottom = 65.0, 680.0, 75.0, 350.0
    x_min, x_max = -3.0, 3.0
    y_min, y_max = -0.5, 3.5
    width = right - left
    height = bottom - top

    def x_of(value: float) -> float:
        return left + width * (value - x_min) / (x_max - x_min)

    def y_of(value: float) -> float:
        return bottom - height * (value - y_min) / (y_max - y_min)

    def gelu(value: float) -> float:
        return 0.5 * value * (1.0 + math.erf(value / math.sqrt(2.0)))

    def derivative(value: float) -> float:
        cdf = 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))
        pdf = math.exp(-0.5 * value * value) / math.sqrt(2.0 * math.pi)
        return cdf + value * pdf

    content: list[str] = [
        _text(372, 30, "GELU 与它的导数", size=21, weight="bold"),
        _text(372, 54, "GELU(x)=xΦ(x)；GELU′(x)=Φ(x)+xφ(x)", size=14, fill=MUTED),
        _text(80, 75, "蓝：GELU", size=13, fill=BLUE, anchor="start"),
        _text(190, 75, "橙：GELU′", size=13, fill=ORANGE, anchor="start"),
    ]
    for value in (-3, -2, -1, 0, 1, 2, 3):
        x = x_of(float(value))
        content.append(_line(x, top, x, bottom, color="#e2e8f0", width=1.0))
        content.append(_text(x, bottom + 20, str(value), size=12, fill=MUTED))
    for value in (0, 1, 2, 3):
        y = y_of(float(value))
        content.append(_line(left, y, right, y, color="#e2e8f0", width=1.0))
        content.append(
            _text(left - 8, y + 4, str(value), size=12, fill=MUTED, anchor="end")
        )
    content.extend(
        [
            _line(left, top, left, bottom, color=INK, width=1.3),
            _line(left, bottom, right, bottom, color=INK, width=1.3),
            _text(372, 388, "x", size=14, fill=INK),
        ]
    )
    for function, color in ((gelu, BLUE), (derivative, ORANGE)):
        points = " ".join(
            f"{x_of(x_min + (x_max - x_min) * index / 160):.1f},{y_of(function(x_min + (x_max - x_min) * index / 160)):.1f}"
            for index in range(161)
        )
        content.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.6" '
            'stroke-linejoin="round" stroke-linecap="round"/>'
        )
    for value, label in ((0.0, "0.5"), (1.0, "1.083"), (-1.0, "-0.083")):
        content.append(_circle(x_of(value), y_of(derivative(value)), 4, fill=ORANGE))
        content.append(
            _text(
                x_of(value) + 8,
                y_of(derivative(value)) - 24,
                label,
                size=12,
                fill=ORANGE,
                anchor="start",
            )
        )
    content.append(
        _text(
            372,
            415,
            "x=0 的斜率是 0.5；x=1 约 1.083；x=-1 约 -0.083",
            size=13,
            fill=MUTED,
        )
    )
    path.write_text(_svg(760, 435, content), encoding="utf-8")


def render_next_token(path: Path) -> None:
    """Draw the one-position shift from input ids to target ids."""
    content: list[str] = [
        _text(380, 30, "next-token：每个位置预测下一个 token", size=22, weight="bold"),
        _text(
            380,
            54,
            "输入 ids[:-1]，目标 ids[1:]；位置 t 对应目标 t",
            size=14,
            fill=MUTED,
        ),
        _text(90, 92, "输入 ids", size=14, fill=BLUE, weight="bold"),
        _text(90, 245, "目标 ids", size=14, fill=ORANGE, weight="bold"),
    ]
    ids = [1, 366, 185, 186, 21]
    targets = [366, 185, 186, 21, 2]
    tokens = ["<bos>", "the cat sat", "on the", "ma", "t"]
    target_tokens = ["the cat sat", "on the", "ma", "t", "<eos>"]
    for index in range(5):
        x = 55 + index * 135
        content.extend(
            [
                _rect(x, 105, 120, 62, fill="#eff6ff", stroke=BLUE),
                _text(x + 60, 130, str(ids[index]), size=17, fill=BLUE, weight="bold"),
                _text(x + 60, 151, tokens[index], size=11, fill=BLUE),
                _rect(x, 260, 120, 62, fill="#fff7ed", stroke=ORANGE),
                _text(
                    x + 60,
                    285,
                    str(targets[index]),
                    size=17,
                    fill=ORANGE,
                    weight="bold",
                ),
                _text(x + 60, 306, target_tokens[index], size=11, fill=ORANGE),
                _line(x + 60, 167, x + 60, 260, color=MUTED, marker=True),
            ]
        )
    content.append(
        _text(
            380,
            365,
            "例：输入 366 的位置，目标是 185；输入 21 的位置，目标是 2",
            size=13,
            fill=MUTED,
        )
    )
    path.write_text(_svg(760, 390, content), encoding="utf-8")


def render_loss_gradient(path: Path) -> None:
    """Draw the forward loss and the p-onehot backward gradient."""
    content: list[str] = [
        _text(380, 30, "交叉熵反向：p − onehot", size=22, weight="bold"),
        _text(
            380,
            54,
            "目标 y=0 时的 1×3 例子；前向是 loss，反向是 logits 的梯度",
            size=14,
            fill=MUTED,
        ),
    ]

    def box(
        x: float, y: float, width: float, height: float, lines: list[str], color: str
    ) -> None:
        content.append(
            _rect(
                x,
                y,
                width,
                height,
                fill="#eff6ff" if color == BLUE else "#fff7ed",
                stroke=color,
            )
        )
        for index, line in enumerate(lines):
            content.append(
                _text(
                    x + width / 2,
                    y + 24 + index * 20,
                    line,
                    size=14,
                    fill=color,
                    weight="bold" if index == 0 else "normal",
                )
            )

    box(40, 100, 190, 58, ["logits z", "[2, 1, 0]"], BLUE)
    box(280, 100, 190, 58, ["softmax p", "[.665, .245, .090]"], BLUE)
    box(520, 100, 190, 58, ["loss", "−log p[0] = 0.408"], BLUE)
    content.extend(
        [
            _line(230, 129, 280, 129, color=BLUE, marker=True, marker_color=BLUE),
            _line(470, 129, 520, 129, color=BLUE, marker=True, marker_color=BLUE),
            _text(380, 70, "前向", size=14, fill=BLUE, weight="bold"),
            _text(380, 220, "反向", size=14, fill=ORANGE, weight="bold"),
            _line(615, 158, 615, 250, color=ORANGE),
            _line(615, 250, 400, 250, color=ORANGE),
            _line(400, 250, 400, 280, color=ORANGE, marker=True, marker_color=ORANGE),
        ]
    )
    box(280, 280, 240, 58, ["onehot(0)", "[1, 0, 0]"], ORANGE)
    box(40, 280, 190, 58, ["p − onehot(0)", "[-.335, .245, .090]"], ORANGE)
    content.extend(
        [
            _line(280, 309, 230, 309, color=ORANGE, marker=True, marker_color=ORANGE),
            _text(
                380,
                370,
                "若 N_t=2，再把每个元素除以 2；梯度形状与 logits 相同",
                size=13,
                fill=MUTED,
            ),
            _text(
                380,
                395,
                "每行梯度之和为 0：正确类概率上升，其他类概率下降",
                size=13,
                fill=MUTED,
            ),
        ]
    )
    path.write_text(_svg(760, 415, content), encoding="utf-8")


def render_derivative_slope(path: Path) -> None:
    """Draw f(w)=3w^2+2w-1 and its tangent at w=1."""
    left, right, top, bottom = 70.0, 500.0, 80.0, 330.0
    x_min, x_max = -0.5, 1.8
    y_min, y_max = -2.0, 13.0
    plot_width = right - left
    plot_height = bottom - top

    def x_of(value: float) -> float:
        return left + plot_width * (value - x_min) / (x_max - x_min)

    def y_of(value: float) -> float:
        return bottom - plot_height * (value - y_min) / (y_max - y_min)

    def f(value: float) -> float:
        return 3.0 * value * value + 2.0 * value - 1.0

    content: list[str] = [
        _text(280, 34, "导数：w=1 处的局部斜率", size=23, weight="bold"),
        (
            f'<text x="280" y="60" font-family="{FONT}" font-size="15" fill="{MUTED}" '
            'text-anchor="middle"><tspan font-style="italic">f</tspan>('
            '<tspan font-style="italic">w</tspan>)=3'
            '<tspan font-style="italic">w</tspan>²+2'
            '<tspan font-style="italic">w</tspan>−1，'
            '<tspan font-style="italic">f</tspan>′(1)=8</text>'
        ),
    ]
    for value in (-2, 0, 2, 4, 6, 8, 10, 12):
        y = y_of(float(value))
        content.append(_line(left, y, right, y, color="#e2e8f0", width=1.0))
        content.append(
            _text(left - 12, y + 5, str(value), size=14, fill=MUTED, anchor="end")
        )
    for value in (-0.5, 0.0, 0.5, 1.0, 1.5):
        x = x_of(value)
        content.append(_line(x, top, x, bottom, color="#e2e8f0", width=1.0))
        content.append(_text(x, bottom + 25, f"{value:g}", size=14, fill=MUTED))
    content.extend(
        [
            _line(left, top, left, bottom, color=INK, width=1.5),
            _line(left, bottom, right, bottom, color=INK, width=1.5),
            f'<text x="24" y="205" transform="rotate(-90 24 205)" font-family="{FONT}" font-size="16" fill="{INK}" text-anchor="middle"><tspan font-style="italic">f</tspan>(<tspan font-style="italic">w</tspan>)</text>',
            f'<text x="285" y="375" font-family="{FONT}" font-size="16" fill="{INK}" text-anchor="middle"><tspan font-style="italic">w</tspan></text>',
        ]
    )
    curve = " ".join(
        f"{x_of(x):.1f},{y_of(f(x)):.1f}"
        for index in range(201)
        for x in (x_min + (x_max - x_min) * index / 200,)
    )
    content.append(
        f'<polyline points="{curve}" fill="none" stroke="{BLUE}" stroke-width="3" '
        'stroke-linejoin="round" stroke-linecap="round"/>'
    )
    content.append(
        _line(
            x_of(0.65),
            y_of(f(1.0) - 8.0 * 0.35),
            x_of(1.35),
            y_of(f(1.0) + 8.0 * 0.35),
            color=INK,
            width=2.0,
        )
    )
    content.append(_circle(x_of(1.0), y_of(f(1.0)), 5, fill=ORANGE))
    content.extend(
        [
            _text(412, y_of(7.5), "切线：斜率 8", size=14, fill=INK, anchor="end"),
            _text(
                280, 405, "按切线估计：w 增加 0.2，f 约增加 1.6", size=14, fill=MUTED
            ),
        ]
    )
    path.write_text(_svg(560, 430, content), encoding="utf-8")


def _slice_plot(
    path: Path,
    *,
    title: str,
    subtitle: str,
    x_label: str,
    y_label: str,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    x_ticks: tuple[float, ...],
    y_ticks: tuple[float, ...],
    function: Callable[[float], float],
    point_x: float,
    slope: float,
    point_label: str,
    tangent_label: str,
    footer: str,
) -> None:
    """Draw one two-variable slice and its tangent."""
    left, right, top, bottom = 55.0, 440.0, 78.0, 280.0
    plot_width = right - left
    plot_height = bottom - top

    def x_of(value: float) -> float:
        return left + plot_width * (value - x_min) / (x_max - x_min)

    def y_of(value: float) -> float:
        return bottom - plot_height * (value - y_min) / (y_max - y_min)

    def f(value: float) -> float:
        return float(function(value))

    content: list[str] = [
        _text(240, 32, title, size=20, weight="bold"),
        _text(240, 56, subtitle, size=14, fill=MUTED),
    ]
    for value in y_ticks:
        y = y_of(value)
        content.append(_line(left, y, right, y, color="#e2e8f0", width=1.0))
        content.append(
            _text(left - 8, y + 4, f"{value:g}", size=12, fill=MUTED, anchor="end")
        )
    for value in x_ticks:
        x = x_of(value)
        content.append(_line(x, top, x, bottom, color="#e2e8f0", width=1.0))
        content.append(_text(x, bottom + 20, f"{value:g}", size=12, fill=MUTED))
    content.extend(
        [
            _line(left, top, left, bottom, color=INK, width=1.3),
            _line(left, bottom, right, bottom, color=INK, width=1.3),
            f'<text x="18" y="180" transform="rotate(-90 18 180)" font-family="{FONT}" font-size="14" fill="{INK}" text-anchor="middle">{y_label}</text>',
            _text(247, 325, x_label, size=14, fill=INK),
        ]
    )
    curve = " ".join(
        f"{x_of(x):.1f},{y_of(f(x)):.1f}"
        for index in range(121)
        for x in (x_min + (x_max - x_min) * index / 120,)
    )
    content.append(
        f'<polyline points="{curve}" fill="none" stroke="{BLUE}" stroke-width="2.5" '
        'stroke-linejoin="round" stroke-linecap="round"/>'
    )
    point_y = f(point_x)
    content.append(
        _line(
            x_of(point_x - 0.3),
            y_of(point_y - 0.3 * slope),
            x_of(point_x + 0.3),
            y_of(point_y + 0.3 * slope),
            color=INK,
            width=1.8,
        )
    )
    content.append(_circle(x_of(point_x), y_of(point_y), 4.5, fill=ORANGE))
    content.extend(
        [
            _text(
                x_of(point_x) + 8,
                y_of(point_y) + 22,
                point_label,
                size=13,
                fill=ORANGE,
                anchor="start",
            ),
            _text(
                x_of(point_x) - 8,
                y_of(point_y) - 18,
                tangent_label,
                size=13,
                fill=INK,
                anchor="end",
            ),
            _text(240, 350, footer, size=13, fill=MUTED),
        ]
    )
    path.write_text(_svg(480, 370, content), encoding="utf-8")


def render_partial_x(path: Path) -> None:
    """Draw the slice f(x,3) and the partial derivative with respect to x."""
    _slice_plot(
        path,
        title="固定 y=3，只看 x",
        subtitle="f(x,3)=3x²+3",
        x_label="x",
        y_label="f(x,3)",
        x_min=1.0,
        x_max=3.0,
        y_min=0.0,
        y_max=30.0,
        x_ticks=(1.0, 1.5, 2.0, 2.5, 3.0),
        y_ticks=(0.0, 10.0, 20.0, 30.0),
        function=lambda value: 3.0 * value * value + 3.0,
        point_x=2.0,
        slope=12.0,
        point_label="x=2，f=15",
        tangent_label="∂f/∂x=12",
        footer="x 增加 0.1，f 约增加 1.2",
    )


def render_partial_y(path: Path) -> None:
    """Draw the slice f(2,y) and the partial derivative with respect to y."""
    _slice_plot(
        path,
        title="固定 x=2，只看 y",
        subtitle="f(2,y)=5y",
        x_label="y",
        y_label="f(2,y)",
        x_min=2.0,
        x_max=4.0,
        y_min=0.0,
        y_max=20.0,
        x_ticks=(2.0, 2.5, 3.0, 3.5, 4.0),
        y_ticks=(0.0, 10.0, 20.0),
        function=lambda value: 5.0 * value,
        point_x=3.0,
        slope=5.0,
        point_label="y=3，f=15",
        tangent_label="∂f/∂y=5",
        footer="y 增加 0.1，f 约增加 0.5",
    )


def _matrix_cells(
    x: float,
    y: float,
    rows: list[list[str]],
    *,
    cell_width: float = 34.0,
    cell_height: float = 30.0,
    fill: str = PANEL,
    stroke: str = BORDER,
    text_fill: str = INK,
    size: int = 13,
    row_fills: list[str] | None = None,
    row_strokes: list[str] | None = None,
    row_text_fills: list[str] | None = None,
) -> str:
    """Return a borderless grid of matrix cells with a shared outline."""
    parts: list[str] = []
    height = cell_height * len(rows)
    width = cell_width * len(rows[0])
    for row_index, row in enumerate(rows):
        row_fill = row_fills[row_index] if row_fills else fill
        row_stroke = row_strokes[row_index] if row_strokes else stroke
        row_text = row_text_fills[row_index] if row_text_fills else text_fill
        for column_index, value in enumerate(row):
            cell_x = x + column_index * cell_width
            cell_y = y + row_index * cell_height
            parts.append(
                f'<rect x="{cell_x:.1f}" y="{cell_y:.1f}" width="{cell_width:.1f}" '
                f'height="{cell_height:.1f}" fill="{row_fill}" stroke="{row_stroke}" stroke-width="1"/>'
            )
            parts.append(
                _text(
                    cell_x + cell_width / 2,
                    cell_y + cell_height / 2 + 4,
                    value,
                    size=size,
                    fill=row_text,
                )
            )
    parts.append(
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="{height:.1f}" '
        f'fill="none" stroke="{stroke}" stroke-width="1"/>'
    )
    return "\n".join(parts)


def render_tensor_matmul(path: Path) -> None:
    """Draw the two matrix products used by the Linear backward."""
    content: list[str] = [
        _text(300, 34, "矩阵乘法的反向：形状与公式", size=22, weight="bold"),
        _text(
            300, 60, "dY 与 Wᵀ 相乘得到 dX；Xᵀ 与 dY 相乘得到 dW", size=15, fill=MUTED
        ),
        _text(178, 92, "dY  [1,2]", size=14, fill=BLUE, anchor="start"),
        _text(268, 92, "Wᵀ  [2,2]", size=14, fill=MUTED, anchor="start"),
        _text(178, 172, "位置（1 行）↓", size=11, fill=MUTED, anchor="start"),
        _text(268, 172, "特征（2 列）→", size=11, fill=MUTED, anchor="start"),
        _text(358, 92, "dX  [1,2]", size=14, fill=ORANGE, anchor="start"),
        _text(195, 222, "Xᵀ  [2,1]", size=14, fill=BLUE, anchor="start"),
        _text(252, 242, "dY  [1,2]", size=14, fill=BLUE, anchor="start"),
        _text(342, 222, "dW  [2,2]", size=14, fill=ORANGE, anchor="start"),
    ]
    content.extend(
        [
            _matrix_cells(
                178, 115, [["1", "-1"]], fill="#eff6ff", stroke=BLUE, text_fill=BLUE
            ),
            _text(256, 140, "×", size=22),
            _matrix_cells(268, 100, [["3", "5"], ["4", "6"]], fill=PANEL),
            _text(346, 140, "=", size=22),
            _matrix_cells(
                358,
                115,
                [["-1", "-1"]],
                fill="#fff7ed",
                stroke=ORANGE,
                text_fill=ORANGE,
            ),
            _matrix_cells(
                195, 246, [["1"], ["2"]], fill="#eff6ff", stroke=BLUE, text_fill=BLUE
            ),
            _text(242, 286, "×", size=22),
            _matrix_cells(
                252, 262, [["1", "-1"]], fill="#eff6ff", stroke=BLUE, text_fill=BLUE
            ),
            _text(330, 286, "=", size=22),
            _matrix_cells(
                342,
                246,
                [["1", "-1"], ["2", "-2"]],
                fill="#fff7ed",
                stroke=ORANGE,
                text_fill=ORANGE,
            ),
            _text(
                300,
                365,
                "dX = dY Wᵀ，dW = Xᵀ dY；矩阵乘法不能交换顺序",
                size=15,
                fill=MUTED,
            ),
        ]
    )
    path.write_text(_svg(600, 390, content), encoding="utf-8")


def render_tensor_embedding(path: Path) -> None:
    """Draw the embedding scatter-add with a repeated token id."""
    content: list[str] = [
        _text(
            300, 34, "Embedding 的反向：按 id 把 dY 加回对应行", size=21, weight="bold"
        ),
        _text(300, 60, "同一个 id 出现两次时，两行梯度相加", size=15, fill=MUTED),
        _text(44, 92, "id", size=14, fill=MUTED, anchor="start"),
        _text(104, 92, "dY [3,2]", size=14, fill=BLUE, anchor="start"),
        _text(405, 92, "dE [3,2]", size=14, fill=ORANGE, anchor="start"),
        _text(300, 82, "特征（C=2 列）→", size=13, fill=MUTED),
    ]
    d_y_rows = [["0.1", "0.2"], ["-0.3", "0.4"], ["0.5", "-0.6"]]
    ids = ("1", "2", "1")
    row_colors = ["#fff7ed", "#eff6ff", "#fff7ed"]
    row_strokes = [ORANGE, BLUE, ORANGE]
    for index, value in enumerate(ids):
        y = 110.0 + index * 38.0
        content.append(
            _rect(
                30, y, 34, 30, fill=row_colors[index], stroke=row_strokes[index], rx=4
            )
        )
        content.append(_text(47, y + 20, value, size=14, fill=row_strokes[index]))
    content.append(
        _matrix_cells(
            104,
            110,
            d_y_rows,
            cell_width=34,
            cell_height=38,
            row_fills=row_colors,
            row_strokes=row_strokes,
            row_text_fills=row_strokes,
        )
    )
    d_e_rows = [["0", "0"], ["0.6", "-0.4"], ["-0.3", "0.4"]]
    d_e_colors = ["#f8fafc", "#fff7ed", "#eff6ff"]
    d_e_strokes = [BORDER, ORANGE, BLUE]
    for index, row in enumerate(d_e_rows):
        y = 110.0 + index * 38.0
        content.append(
            _text(376, y + 20, str(index), size=14, fill=MUTED, anchor="end")
        )
        content.append(
            _matrix_cells(
                390,
                y,
                [row],
                cell_width=40,
                cell_height=38,
                fill=d_e_colors[index],
                stroke=d_e_strokes[index],
                text_fill=d_e_strokes[index],
            )
        )
    # dY[0] and dY[2] are both id=1: route them to one junction, then into dE[1].
    content.extend(
        [
            '<polyline points="172,129 220,129 220,150 390,150 390,167" fill="none" stroke="#ea580c" stroke-width="2"/>',
            '<polyline points="172,205 260,205 260,184 390,184 390,167" fill="none" stroke="#ea580c" stroke-width="2"/>',
            '<line x1="390" y1="184" x2="390" y2="167" stroke="#ea580c" stroke-width="2" marker-end="url(#arrow-orange)"/>',
            '<polyline points="172,167 300,167 300,181" fill="none" stroke="#2563eb" stroke-width="2"/>',
            '<polyline points="300,187 300,205 390,205" fill="none" stroke="#2563eb" stroke-width="2" marker-end="url(#arrow-blue)"/>',
            _text(
                104, 275, "dY[0] + dY[2] → dE[1]", size=14, fill=ORANGE, anchor="start"
            ),
            _text(104, 305, "dY[1] → dE[2]", size=14, fill=BLUE, anchor="start"),
            _text(300, 345, "id 0 没被查到：dE[0] 保持 0", size=14, fill=MUTED),
        ]
    )
    path.write_text(_svg(600, 370, content), encoding="utf-8")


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
            _text(338, 396, "割线", size=15, fill=ORANGE, anchor="start"),
            _text(x_of(1.0), y_of(1.0) + 29, "x=1", size=15, fill=INK, anchor="middle"),
        ]
    )
    path.write_text(_svg(900, 540, content), encoding="utf-8")


def render_scalar_model(path: Path) -> None:
    """Draw the one-position scalar model used to introduce the chain rule."""
    columns = [10.0, 170.0, 360.0, 550.0, 740.0]
    widths = [120.0, 150.0, 150.0, 150.0, 150.0]
    top = 120.0
    height = 84.0
    content: list[str] = [
        _text(
            450,
            36,
            "单位置标量模型：两线性层 + 非线性 + 平方损失",
            size=23,
            weight="bold",
        ),
        _text(450, 64, "一个位置、一个标量特征；不是 TinyGPT", size=15, fill=MUTED),
    ]
    boxes = [
        ("输入", "x = 2", ""),
        ("第一层 Linear", "z = w₁x+b₁", "= 2"),
        ("非线性", "a = φ(z) = z²", "= 4"),
        ("第二层 Linear", "y = w₂a+b₂", "= 11"),
        ("平方损失", "L = (y−t)²", "= 4"),
    ]
    for index, (title, formula, value) in enumerate(boxes):
        x = columns[index]
        content.append(
            _rect(x, top, widths[index], height, fill="#eff6ff", stroke=BLUE)
        )
        content.append(
            _text(x + widths[index] / 2, top + 23, title, size=14, fill=MUTED)
        )
        content.append(
            _text(
                x + widths[index] / 2,
                top + 49,
                formula,
                size=17,
                fill=BLUE,
                weight="bold",
            )
        )
        if value:
            content.append(
                _text(
                    x + widths[index] / 2,
                    top + 72,
                    value,
                    size=17,
                    fill=BLUE,
                    weight="bold",
                )
            )
    # Trainable parameters are called out above the two Linear layers.
    content.extend(
        [
            _text(255, 96, "w₁=0.5，b₁=1（可训练）", size=14, fill=ORANGE),
            _text(615, 96, "w₂=3，b₂=−1（可训练）", size=14, fill=ORANGE),
            _text(805, 96, "目标 t=9", size=14, fill=MUTED),
        ]
    )
    for index in range(len(columns) - 1):
        left = columns[index] + widths[index]
        right = columns[index + 1]
        content.append(
            _line(
                left,
                top + height / 2,
                right,
                top + height / 2,
                color=BLUE,
                width=2.0,
                marker=True,
            )
        )
    content.append(
        _text(
            300,
            250,
            "4 个可训练参数：w₁、b₁、w₂、b₂",
            size=16,
            fill=ORANGE,
            weight="bold",
        )
    )
    content.append(
        _text(
            450,
            282,
            "前向：x → z → a → y → L；反向时按相反顺序传梯度",
            size=15,
            fill=MUTED,
        )
    )
    content.append(
        _text(
            450,
            312,
            "这里没有批次和矩阵；它只是把链式法则和“层”对应起来的最小模型",
            size=15,
            fill=MUTED,
        )
    )
    path.write_text(_svg(900, 340, content), encoding="utf-8")


def render_chain_rule(path: Path) -> None:
    """Draw the four-stage scalar model and its reverse pass."""
    columns = [20.0, 200.0, 380.0, 560.0, 740.0]
    width = 140.0
    forward_top = 100.0
    backward_top = 300.0
    box_height = 76.0
    content: list[str] = [
        _text(450, 36, "链式法则：单位置标量模型的逐层反传", size=23, weight="bold"),
        _text(450, 62, "L = ℓ(h(φ(g(x))))；上排前向，下排反向", size=16, fill=MUTED),
    ]
    forward = [
        ("x = 2", ""),
        ("z = 0.5x+1", "= 2"),
        ("a = z²", "= 4"),
        ("y = 3a−1", "= 11"),
        ("L = (y−9)²", "= 4"),
    ]
    for index, (first, second) in enumerate(forward):
        x = columns[index]
        content.append(
            _rect(x, forward_top, width, box_height, fill="#eff6ff", stroke=BLUE)
        )
        baseline = forward_top + (30 if second else 44)
        content.append(
            _text(x + width / 2, baseline, first, size=17, fill=BLUE, weight="bold")
        )
        if second:
            content.append(
                _text(
                    x + width / 2,
                    baseline + 25,
                    second,
                    size=17,
                    fill=BLUE,
                    weight="bold",
                )
            )
    labels = ["g", "φ", "h", "ℓ"]
    for index, label in enumerate(labels):
        left = columns[index] + width
        right = columns[index + 1]
        content.append(
            _line(
                left,
                forward_top + box_height / 2,
                right,
                forward_top + box_height / 2,
                color=BLUE,
                width=2.0,
                marker=True,
            )
        )
        content.append(
            _text((left + right) / 2, forward_top - 12, label, size=15, fill=ORANGE)
        )
    backward = ["∂L/∂x = 24", "∂L/∂z = 48", "∂L/∂a = 12", "∂L/∂y = 4", "∂L/∂L = 1"]
    for index, value in enumerate(backward):
        x = columns[index]
        content.append(
            _rect(x, backward_top, width, box_height, fill="#fff7ed", stroke=ORANGE)
        )
        content.append(
            _text(
                x + width / 2,
                backward_top + 44,
                value,
                size=16,
                fill=ORANGE,
                weight="bold",
            )
        )
    local_labels = ["×0.5", "×4", "×3", "×4"]
    for index, label in enumerate(local_labels):
        left = columns[index] + width
        right = columns[index + 1]
        content.append(
            _line(
                right,
                backward_top + box_height / 2,
                left,
                backward_top + box_height / 2,
                color=ORANGE,
                width=2.0,
                marker=True,
            )
        )
        content.append(
            _text(
                (left + right) / 2,
                backward_top + box_height + 24,
                label,
                size=14,
                fill=ORANGE,
            )
        )
    content.append(
        _line(
            810,
            forward_top + box_height,
            810,
            backward_top,
            color=ORANGE,
            width=1.5,
            dash="7 6",
            marker=True,
        )
    )
    content.append(_text(825, 242, "反向传播", size=14, fill=ORANGE, anchor="start"))
    content.append(
        _text(
            450, 450, "∂L/∂x = 4 × 3 × 4 × 0.5 = 24", size=20, fill=INK, weight="bold"
        )
    )
    content.append(
        _text(450, 478, "从输出往输入，乘每一段的局部导数", size=15, fill=MUTED)
    )
    path.write_text(_svg(900, 520, content), encoding="utf-8")


def render_autograd_graph(path: Path) -> None:
    """Draw the tiny a,b -> c=a*b -> d=c+1 graph with reverse adjoints."""
    content: list[str] = [
        _text(450, 38, "自动微分：前向计算值 + 反向 adjoint", size=24, weight="bold"),
        _text(
            450, 64, "蓝色：前向值　橙色：从输出往回累积的 adjoint", size=15, fill=MUTED
        ),
    ]
    nodes = [
        (210.0, 100.0, 140.0, 72.0, "a = 2", "dL/da = 3 = b", "end"),
        (550.0, 100.0, 140.0, 72.0, "b = 3", "dL/db = 2 = a", "start"),
        (360.0, 240.0, 180.0, 72.0, "c = a·b = 6", "dL/dc = 1", "start"),
        (360.0, 380.0, 180.0, 72.0, "d = c+1 = 7", "dL/dd = 1", "start"),
    ]
    for x, y, width, height, label, adjoint, anchor in nodes:
        content.append(_rect(x, y, width, height, fill="#eff6ff", stroke=BLUE))
        content.append(
            _text(x + width / 2, y + 44, label, size=18, fill=BLUE, weight="bold")
        )
        adjoint_x = x - 12 if anchor == "end" else x + width + 12
        content.append(
            _text(adjoint_x, y + 44, adjoint, size=14, fill=ORANGE, anchor=anchor)
        )
    content.extend(
        [
            _line(280, 172, 450, 240, color=BLUE, width=2.0, marker=True),
            _line(620, 172, 450, 240, color=BLUE, width=2.0, marker=True),
            _line(450, 312, 450, 380, color=BLUE, width=2.0, marker=True),
            _text(475, 350, "+1", size=16, fill=MUTED, anchor="start"),
        ]
    )
    content.append(
        _text(450, 492, "反向传播：dL/da = b = 3，dL/db = a = 2", size=16, fill=ORANGE)
    )
    path.write_text(_svg(900, 540, content), encoding="utf-8")


def render_loss_pipeline(path: Path) -> None:
    """Draw the section 3.1 evaluation pipeline; nothing is trained."""
    cx = 280.0
    content: list[str] = [
        _text(cx, 42, "3.1 只评估，不训练", size=25, weight="bold"),
    ]
    top = 80.0
    height = _frame_height([20], [])
    baselines = _baselines(top, [20], [])
    content.extend(
        [
            _rect(cx - 250, top, 500, height),
            _text(
                cx, baselines[0], "7 对 next-token（最后一个 token → 目标）", size=19
            ),
        ]
    )

    content.append(_down_arrow(top + height, cx))
    top += height + STAGE_ARROW
    sizes, gaps = [20, 17, 16], [30.0, 24.0]
    height = _frame_height(sizes, gaps)
    baselines = _baselines(top, sizes, gaps)
    content.extend(
        [
            _rect(cx - 250, top, 500, height),
            _text(
                cx, baselines[0], "TinyGPT（第 2 章，固定权重）", size=19, weight="bold"
            ),
            _text(cx, baselines[1], "12,928 个参数；本节不更新", size=17),
            _text(cx, baselines[2], "输出 512 个 logits", size=16, fill=MUTED),
        ]
    )

    content.append(_down_arrow(top + height, cx))
    top += height + STAGE_ARROW
    sizes, gaps = [20, 17], [32.0]
    height = _frame_height(sizes, gaps)
    baselines = _baselines(top, sizes, gaps)
    content.extend(
        [
            _rect(cx - 230, top, 460, height),
            _text(cx, baselines[0], "softmax", size=20, weight="bold"),
            _text(cx, baselines[1], "每个位置得到 512 个 token 的概率", size=17),
        ]
    )

    content.append(_down_arrow(top + height, cx))
    top += height + STAGE_ARROW
    sizes, gaps = [20, 21], [33.0]
    height = _frame_height(sizes, gaps)
    baselines = _baselines(top, sizes, gaps)
    content.extend(
        [
            _rect(cx - 230, top, 460, height),
            _text(cx, baselines[0], "平均损失", size=20, weight="bold"),
            (
                f'<text x="{cx}" y="{baselines[1]}" font-family="{FONT}" font-size="21" fill="{INK}" text-anchor="middle">'
                '<tspan font-style="italic">L</tspan> = −(1/<tspan font-style="italic">N</tspan>'
                '<tspan dy="4" font-size="14">t</tspan><tspan dy="-4">) Σ log </tspan>'
                '<tspan font-style="italic">p</tspan><tspan dy="4" font-size="14">i</tspan></text>'
            ),
        ]
    )

    footer = top + height + 36.0
    content.append(
        _text(
            cx,
            footer,
            "评估固定权重；不更新任何参数",
            size=17,
            fill=MUTED,
        )
    )
    canvas_height = round(footer + TEXT_DESCENT * 17 + 24.0)
    path.write_text(_svg(560, canvas_height, content), encoding="utf-8")


def render_loss_comparison(path: Path) -> None:
    """Draw the three average losses; all stay near random guessing."""
    rows = build_report()
    left, right, top, bottom = 72.0, 488.0, 92.0, 420.0
    max_loss = 6.6
    plot_height = bottom - top
    bar_width = 80.0
    centers = [left + 58.0 + index * 150.0 for index in range(len(rows))]

    content: list[str] = [
        _text(
            280,
            34,
            "同一小数据集上的平均 loss（只评估，不训练）",
            size=22,
            weight="bold",
        ),
        _text(
            72,
            62,
            "虚线：均匀预测的 loss（约 6.238）",
            size=15,
            fill=MUTED,
            anchor="start",
        ),
    ]
    for value in (0.0, 2.0, 4.0, 6.0):
        y = bottom - plot_height * value / max_loss
        content.append(_line(left, y, right, y, color="#e2e8f0", width=1.0))
        content.append(
            _text(left - 12, y + 5, f"{value:.1f}", size=14, fill=MUTED, anchor="end")
        )
    content.extend(
        [
            _line(left, top, left, bottom, color=INK, width=1.5),
            _line(left, bottom, right, bottom, color=INK, width=1.5),
            f'<text x="20" y="256" transform="rotate(-90 20 256)" font-family="{FONT}" font-size="15" fill="{INK}" text-anchor="middle">平均 loss</text>',
        ]
    )
    labels = ["seed 7", "seed 1", "均匀"]
    colors = [BLUE, ORANGE, "#64748b"]
    for center, row, label, color in zip(centers, rows, labels, colors, strict=True):
        height = plot_height * row.loss / max_loss
        content.append(
            _rect(
                center - bar_width / 2,
                bottom - height,
                bar_width,
                height,
                fill=color,
                stroke=color,
            )
        )
        content.append(
            _text(
                center,
                bottom - height - 12,
                f"{row.loss:.3f}",
                size=17,
                fill=color,
                weight="bold",
            )
        )
        content.append(_text(center, bottom + 27, label, size=16, fill=INK))
    chance_y = bottom - plot_height * math.log(MODEL_CONFIG.vocab_size) / max_loss
    content.append(
        _line(left, chance_y, right, chance_y, color="#475569", width=1.5, dash="7 6")
    )
    footer = bottom + 58
    content.append(
        _text(
            280,
            footer,
            "seed 7 = 第 2 章权重；seed 1 = 另一组随机权重",
            size=15,
            fill=MUTED,
        )
    )
    content.append(
        _text(
            280,
            footer + 22,
            "三组都在随机猜测附近；换种子没有让模型学会预测",
            size=15,
            fill=MUTED,
        )
    )
    path.write_text(
        _svg(560, round(footer + 22 + TEXT_DESCENT * 15 + 23.0), content),
        encoding="utf-8",
    )


def render_log_loss_curve(path: Path) -> None:
    """Draw -log p for p in (0, 1] with the section's sample points."""
    left, right, top, bottom = 72.0, 500.0, 80.0, 350.0
    max_loss = 5.0
    plot_width = right - left
    plot_height = bottom - top

    def x_of(probability: float) -> float:
        return left + plot_width * probability

    def y_of(loss: float) -> float:
        return bottom - plot_height * loss / max_loss

    content: list[str] = [
        (
            f'<text x="280" y="36" font-family="{FONT}" font-size="23" fill="{INK}" '
            'text-anchor="middle" font-weight="bold">−log <tspan font-style="italic">p</tspan>'
            "：概率越低，惩罚越大</text>"
        ),
        (
            f'<text x="280" y="62" font-family="{FONT}" font-size="15" fill="{MUTED}" '
            'text-anchor="middle">纵轴：−log <tspan font-style="italic">p</tspan>；'
            '横轴：正确目标的概率 <tspan font-style="italic">p</tspan></text>'
        ),
    ]
    for value in (0, 1, 2, 3, 4, 5):
        y = y_of(float(value))
        content.append(_line(left, y, right, y, color="#e2e8f0", width=1.0))
        content.append(
            _text(left - 12, y + 5, str(value), size=14, fill=MUTED, anchor="end")
        )
    for value in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = x_of(value)
        content.append(_line(x, top, x, bottom, color="#e2e8f0", width=1.0))
        content.append(_text(x, bottom + 25, f"{value:g}", size=14, fill=MUTED))
    content.extend(
        [
            _line(left, top, left, bottom, color=INK, width=1.5),
            _line(left, bottom, right, bottom, color=INK, width=1.5),
            f'<text x="26" y="215" transform="rotate(-90 26 215)" font-family="{FONT}" font-size="16" fill="{INK}" text-anchor="middle">−log <tspan font-style="italic">p</tspan></text>',
            f'<text x="286" y="400" font-family="{FONT}" font-size="16" fill="{INK}" text-anchor="middle"><tspan font-style="italic">p</tspan>（正确目标的概率）</text>',
        ]
    )
    points = " ".join(
        f"{x_of(index / 240):.1f},{y_of(-math.log(index / 240)):.1f}"
        for index in range(2, 241)
    )
    content.append(
        f'<polyline points="{points}" fill="none" stroke="{BLUE}" stroke-width="3" '
        'stroke-linejoin="round" stroke-linecap="round"/>'
    )
    samples = [
        (0.01, "0.01 → 4.605", 12.0, -12.0, "start"),
        (0.1, "0.1 → 2.303", 12.0, -18.0, "start"),
        (0.5, "0.5 → 0.693", 12.0, -16.0, "start"),
        (0.99, "0.99 → 0.010", -14.0, -36.0, "end"),
    ]
    for probability, label, dx, dy, anchor in samples:
        x = x_of(probability)
        y = y_of(-math.log(probability))
        content.append(_circle(x, y, 5, fill=ORANGE))
        content.append(
            _text(x + dx, y + dy, label, size=14, fill=ORANGE, anchor=anchor)
        )
    content.append(
        f'<text x="280" y="428" font-family="{FONT}" font-size="15" fill="{MUTED}" '
        'text-anchor="middle"><tspan font-style="italic">p</tspan> 越小，−log '
        '<tspan font-style="italic">p</tspan> 越大；<tspan font-style="italic">p</tspan>=1 时为 0</text>'
    )
    path.write_text(_svg(560, 456, content), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, default=1)
    parser.add_argument("--metrics", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.metrics or DEFAULT_STAGE2_METRICS
    if args.stage == 1:
        architecture = args.output_dir / "architecture-3.1.svg"
        loss = args.output_dir / "loss-3.1.svg"
        curve = args.output_dir / "loss-curve-3.1.svg"
        render_loss_pipeline(architecture)
        render_loss_comparison(loss)
        render_log_loss_curve(curve)
    elif args.stage == 2:
        metrics2 = load_stage2_metrics(metrics_path)
        architecture = args.output_dir / "architecture-3.2.svg"
        loss = args.output_dir / "loss-3.2.svg"
        render_architecture_stage2(metrics2, architecture)
        render_loss_stage2(metrics2, loss)
        render_derivative_slope(args.output_dir / "02-derivative.svg")
        render_partial_x(args.output_dir / "02-partial-x.svg")
        render_partial_y(args.output_dir / "02-partial-y.svg")
        render_scalar_model(args.output_dir / "03-scalar-model.svg")
        render_tensor_matmul(args.output_dir / "03-tensor-matmul.svg")
        render_tensor_embedding(args.output_dir / "03-tensor-embedding.svg")
        render_gradient_slope(args.output_dir / "02-gradient-slope.svg")
        render_chain_rule(args.output_dir / "03-chain-rule.svg")
        render_autograd_graph(args.output_dir / "04-autograd-graph.svg")
    elif args.stage == 3:
        metrics3 = load_stage2_metrics(args.metrics or DEFAULT_STAGE3_METRICS)
        architecture = args.output_dir / "architecture-3.3.svg"
        loss = args.output_dir / "loss-3.3.svg"
        render_architecture_stage2(metrics3, architecture, stage=3)
        render_loss_stage2(metrics3, loss, stage=3, max_loss=3.5)
        render_parameter(args.output_dir / "05-parameter.svg")
    elif args.stage == 4:
        metrics4 = load_stage2_metrics(args.metrics or DEFAULT_STAGE4_METRICS)
        architecture = args.output_dir / "architecture-3.4.svg"
        loss = args.output_dir / "loss-3.4.svg"
        render_architecture_stage2(metrics4, architecture, stage=4, all_trainable=True)
        render_loss_stage2(metrics4, loss, stage=4, max_loss=3.5, all_trainable=True)
        render_linear_backward(args.output_dir / "06-linear-backward.svg")
        render_embedding_scatter(args.output_dir / "07-embedding-scatter.svg")
    elif args.stage == 5:
        metrics5 = load_stage2_metrics(args.metrics or DEFAULT_STAGE5_METRICS)
        architecture = args.output_dir / "architecture-3.5.svg"
        loss = args.output_dir / "loss-3.5.svg"
        render_architecture_stage2(metrics5, architecture, stage=5, all_trainable=True)
        render_loss_stage2(metrics5, loss, stage=5, max_loss=3.5, all_trainable=True)
        render_layer_norm_backward(args.output_dir / "08-layernorm-backward.svg")
    elif args.stage == 6:
        metrics6 = load_stage2_metrics(args.metrics or DEFAULT_STAGE6_METRICS)
        architecture = args.output_dir / "architecture-3.6.svg"
        loss = args.output_dir / "loss-3.6.svg"
        render_architecture_stage2(metrics6, architecture, stage=6, all_trainable=True)
        render_loss_stage2(metrics6, loss, stage=6, max_loss=3.5, all_trainable=True)
        render_gelu_curve(args.output_dir / "09-gelu-tanh.svg", exact=False)
        render_gelu_curve(args.output_dir / "10-gelu-exact.svg", exact=True)
        render_gelu_phi_erf(args.output_dir / "12-gelu-phi-erf.svg")
        render_gelu_derivative(args.output_dir / "11-gelu-derivative.svg")
    elif args.stage == 7:
        metrics7 = load_stage2_metrics(args.metrics or DEFAULT_STAGE7_METRICS)
        architecture = args.output_dir / "architecture-3.7.svg"
        loss = args.output_dir / "loss-3.7.svg"
        render_architecture_stage2(metrics7, architecture, stage=7, all_trainable=True)
        render_loss_stage2(metrics7, loss, stage=7, max_loss=3.5, all_trainable=True)
        render_next_token(args.output_dir / "13-next-token.svg")
        render_loss_gradient(args.output_dir / "14-loss-gradient.svg")
    elif args.stage == 8:
        metrics8 = load_stage2_metrics(args.metrics or DEFAULT_STAGE8_METRICS)
        metrics7 = (
            load_stage2_metrics(DEFAULT_STAGE7_METRICS)
            if DEFAULT_STAGE7_METRICS.exists()
            else None
        )
        architecture = args.output_dir / "architecture-3.8.svg"
        loss = args.output_dir / "loss-3.8.svg"
        render_architecture_stage2(metrics8, architecture, stage=8, all_trainable=True)
        render_loss_stage2(
            metrics8,
            loss,
            stage=8,
            max_loss=3.5,
            all_trainable=True,
            steps=400,
            compare_metrics=metrics7,
        )
        render_gradient_check(args.output_dir / "16-gradient-check.svg")
    else:
        raise NotImplementedError(
            f"unsupported stage {args.stage}; implemented figure stages are 1-8"
        )
    print(f"architecture: {architecture}")
    print(f"loss: {loss}")


if __name__ == "__main__":
    main()
