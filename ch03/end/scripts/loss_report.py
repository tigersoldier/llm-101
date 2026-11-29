"""Print the section 3.1 loss comparison; this script does not train."""

from __future__ import annotations

from llm101.loss_report import build_report


def main() -> None:
    for row in build_report():
        print(f"{row.name}：平均 loss {row.loss:.6f}")


if __name__ == "__main__":
    main()
