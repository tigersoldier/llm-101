"""Print a small English/Chinese tokenizer report."""

from __future__ import annotations

from pathlib import Path

from llm101.tokenizer import BPETokenizer, ReportRow, build_report

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "samples"


def _lines(name: str) -> list[str]:
    return (SAMPLES_DIR / name).read_text(encoding="utf-8").splitlines()


def _training_texts() -> list[str]:
    return _lines("english.txt") + _lines("chinese.txt")


def _report_items() -> list[tuple[str, str]]:
    items = [
        ("英文样例", "the cat sat on the mat"),
        ("中文样例", "小猫坐在垫子上"),
    ]
    for index, line in enumerate(_lines("heldout_english.txt"), start=1):
        items.append((f"英文留出 {index}", line))
    for index, line in enumerate(_lines("heldout_chinese.txt"), start=1):
        items.append((f"中文留出 {index}", line))
    return items


def format_table(rows: list[ReportRow]) -> str:
    header = f"{'文本':<12}{'字符':>6}{'token':>8}{'压缩率':>8}{'未知':>6}"
    lines = [header, "-" * len(header)]
    for row in rows:
        lines.append(
            f"{row.label:<12}{row.chars:>6}{row.tokens:>8}"
            f"{row.ratio:>8.2f}{row.unknowns:>6}"
        )
    return "\n".join(lines)


def main() -> None:
    tokenizer = BPETokenizer.train(_training_texts(), 512, min_frequency=2)
    rows = build_report(tokenizer, _report_items())
    print("stage 5 | tokenizer report")
    print(f"vocab size       {tokenizer.vocab_size}")
    print(f"alphabet         {len(tokenizer.initial_tokens)}")
    print(f"merges           {len(tokenizer.merges)}")
    print()
    print(format_table(rows))


if __name__ == "__main__":
    main()
