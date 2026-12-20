"""Render the section 4.1 attention-backward mechanism figure."""

from __future__ import annotations

import argparse
from pathlib import Path
from xml.sax.saxutils import escape

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PROJECT_ROOT.parents[1]
DEFAULT_OUTPUT = (
    REPOSITORY_ROOT / "docs" / "assets" / "ch04" / "01-attention-backward.svg"
)

INK = "#1f2937"
MUTED = "#64748b"
BORDER = "#cbd5e1"
PANEL = "#f8fafc"
BLUE = "#2563eb"
BLUE_FILL = "#eff6ff"
ORANGE = "#ea580c"
ORANGE_FILL = "#fff7ed"
FONT = "system-ui, 'Noto Sans CJK SC', 'Noto Sans SC', sans-serif"


def _text(
    x: float,
    y: float,
    value: str,
    *,
    size: int = 14,
    fill: str = INK,
    anchor: str = "middle",
    weight: str = "normal",
) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" '
        f'font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
        f'font-weight="{weight}">{escape(value)}</text>'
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


def _line(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    color: str = MUTED,
    width: float = 1.5,
    marker: bool = False,
    marker_color: str = MUTED,
    dash: str | None = None,
) -> str:
    marker_id = "arrow"
    if marker_color == ORANGE:
        marker_id = "arrow-orange"
    elif marker_color == BLUE:
        marker_id = "arrow-blue"
    marker_attr = f' marker-end="url(#{marker_id})"' if marker else ""
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{color}" stroke-width="{width}"{dash_attr}{marker_attr}/>'
    )


def _svg(width: int, height: int, content: list[str]) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img">\n'
        '<defs>'
        '<marker id="arrow" markerWidth="10" markerHeight="8" refX="9" refY="4" '
        'orient="auto"><path d="M0,0 L10,4 L0,8 z" fill="#64748b"/></marker>'
        '<marker id="arrow-blue" markerWidth="10" markerHeight="8" refX="9" refY="4" '
        'orient="auto"><path d="M0,0 L10,4 L0,8 z" fill="#2563eb"/></marker>'
        '<marker id="arrow-orange" markerWidth="10" markerHeight="8" refX="9" refY="4" '
        'orient="auto"><path d="M0,0 L10,4 L0,8 z" fill="#ea580c"/></marker>'
        '</defs>\n'
        '<rect width="100%" height="100%" fill="#ffffff"/>\n'
        + "\n".join(content)
        + "\n</svg>\n"
    )


def _box(
    x: float,
    y: float,
    width: float,
    height: float,
    title: str,
    subtitle: str,
    *,
    color: str,
    fill: str,
) -> list[str]:
    center = x + width / 2
    return [
        _rect(x, y, width, height, fill=fill, stroke=color),
        _text(center, y + 25, title, size=15, fill=color, weight="bold"),
        _text(center, y + 47, subtitle, size=12, fill=color),
    ]


def render_attention_backward(path: Path) -> None:
    content: list[str] = [
        _text(
            430,
            32,
            "注意力反向：dA、dV 与 softmax 的 dS",
            size=22,
            weight="bold",
        ),
        _text(
            430,
            58,
            "固定样例 B=2、H=2、T=3、D=4；蓝色是前向，橙色是反向",
            size=14,
            fill=MUTED,
        ),
        _text(430, 86, "前向：因果掩码之后做 softmax", size=14, fill=BLUE, weight="bold"),
    ]

    # Forward band: scores -> causal mask -> softmax -> A.
    boxes = [
        (78, 150, "scores", "[B,H,T,T]"),
        (263, 160, "因果掩码", "上三角 → −∞"),
        (458, 125, "softmax", "每行归一化"),
        (618, 165, "A [B,H,T,T]", "上三角 = 0"),
    ]
    for x, width, title, subtitle in boxes:
        content.extend(
            _box(x, 100, width, 62, title, subtitle, color=BLUE, fill=BLUE_FILL)
        )
    for start, end in ((228, 263), (423, 458), (583, 618)):
        content.append(
            _line(
                start,
                131,
                end,
                131,
                color=BLUE,
                marker=True,
                marker_color=BLUE,
            )
        )

    # Reverse band: dO -> dA and dV.
    content.append(
        _text(
            430,
            190,
            "反向：先 dA、dV，再由 softmax 得到 dS",
            size=14,
            fill=ORANGE,
            weight="bold",
        )
    )
    content.extend(
        _box(
            340,
            204,
            180,
            58,
            "dO [B,H,T,D]",
            "上下文的上游梯度",
            color=ORANGE,
            fill=ORANGE_FILL,
        )
    )
    content.append(_line(430, 262, 430, 290, color=ORANGE, marker=False))
    content.append(_line(230, 290, 630, 290, color=ORANGE, marker=False))
    content.append(_line(230, 290, 230, 316, color=ORANGE, marker=True, marker_color=ORANGE))
    content.append(_line(630, 290, 630, 316, color=ORANGE, marker=True, marker_color=ORANGE))

    content.extend(
        _box(
            85,
            318,
            290,
            70,
            "dA = dO Vᵀ",
            "形状 [B,H,T,T]；使用缓存 V",
            color=ORANGE,
            fill=ORANGE_FILL,
        )
    )
    content.extend(
        _box(
            485,
            318,
            290,
            70,
            "dV = Aᵀ dO",
            "形状 [B,H,T,D]；使用缓存 A",
            color=ORANGE,
            fill=ORANGE_FILL,
        )
    )

    # dA -> softmax backward -> dS.
    content.append(
        _line(230, 388, 230, 423, color=ORANGE, marker=True, marker_color=ORANGE)
    )
    content.append(
        _rect(75, 425, 310, 88, fill=ORANGE_FILL, stroke=ORANGE)
    )
    content.append(_text(230, 450, "softmax 反向", size=15, fill=ORANGE, weight="bold"))
    content.append(
        _text(
            230,
            474,
            "dS = A ⊙ (dA − rowsum(dA ⊙ A))",
            size=13,
            fill=ORANGE,
        )
    )
    content.append(
        _text(
            230,
            497,
            "[B,H,T,T]；掩码上三角仍为 0",
            size=12,
            fill=ORANGE,
        )
    )

    # Mini sample matrix A[0,0] from the fixed run.
    matrix_title_x = 646
    content.append(
        _text(
            matrix_title_x,
            408,
            "缓存 A[0,0]（固定样例，保留 4 位小数）",
            size=12,
            fill=BLUE,
            weight="bold",
        )
    )
    content.append(
        _text(
            matrix_title_x,
            430,
            "key 位置 j（T 列）→",
            size=11,
            fill=MUTED,
        )
    )
    values = [
        ["1.0000", "0", "0"],
        ["0.5003", "0.4997", "0"],
        ["0.3334", "0.3335", "0.3330"],
    ]
    cell_width = 54
    cell_height = 34
    grid_x = 565
    grid_y = 456
    for column in range(3):
        content.append(
            _text(
                grid_x + (column + 0.5) * cell_width,
                447,
                f"j={column}",
                size=10,
                fill=MUTED,
            )
        )
    for row in range(3):
        content.append(
            _text(
                grid_x - 13,
                grid_y + (row + 0.5) * cell_height + 3,
                f"i={row}",
                size=10,
                fill=MUTED,
                anchor="end",
            )
        )
        for column in range(3):
            masked = column > row
            x = grid_x + column * cell_width
            y = grid_y + row * cell_height
            content.append(
                f'<rect x="{x}" y="{y}" width="{cell_width}" height="{cell_height}" '
                f'fill="{"#e2e8f0" if masked else "#ffffff"}" '
                f'stroke="#94a3b8" stroke-width="1"/>'
            )
            content.append(
                _text(
                    x + cell_width / 2,
                    y + 22,
                    values[row][column],
                    size=10,
                    fill=MUTED if masked else INK,
                )
            )
    content.append(
        f'<text x="500" y="507" font-family="{FONT}" font-size="11" '
        f'fill="{MUTED}" text-anchor="middle" '
        f'transform="rotate(-90 500 507)">query 位置 i</text>'
    )
    content.append(
        _text(
            430,
            596,
            "A 的严格上三角（i < j）为 0，所以 dS 的同一批位置也为 0；",
            size=13,
            fill=INK,
        )
    )
    content.append(
        _text(
            430,
            620,
            "dA 在掩码位置可以非零（如 dA[1,2]），但会被 A=0 乘掉。",
            size=13,
            fill=INK,
        )
    )
    content.append(
        _text(
            430,
            654,
            "dS 每行之和为 0；图中数值来自固定 seed 的随机初始化，仅用于示例。",
            size=12,
            fill=MUTED,
        )
    )
    content.append(
        _text(
            430,
            678,
            "dA/dV 对 float64 中心差分最大相对误差 4.064e-08 / 2.190e-10。",
            size=12,
            fill=MUTED,
        )
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_svg(860, 710, content), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    render_attention_backward(args.output)
    print(f"01-attention-backward: {args.output}")


if __name__ == "__main__":
    main()
