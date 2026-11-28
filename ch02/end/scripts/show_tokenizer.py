"""Print the tokenizer pipeline state after a given section.

Stages 1–7 are implemented through section 2.7.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import torch
from llm101.baseline import (
    CHINESE_SAMPLE,
    ENGLISH_SAMPLE,
    BaselineReport,
    context_error,
)
from llm101.baseline import (
    build_report as build_baseline_report,
)

from llm101.model import GPTConfig, TinyGPT
from llm101.tokenizer import BPETokenizer, Pair, build_report, learn_merges, merge_pair

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "samples"
DEMO_TEXTS: tuple[str, ...] = (
    "the cat sat on the mat",
    "the cat sat on the mat",
    "the cat sat on the mat",
    "the cat sat on a mat",
    "the cat is on the mat",
    "小猫坐在垫子上",
    "小猫坐在垫子上",
    "小猫坐在垫子上",
    "小猫坐在垫子旁边",
    "小猫坐在垫子上玩",
)


def _line(label: str, value: object) -> None:
    print(f"{label:<16}{value}")


def _print_report(report: BaselineReport) -> None:
    error = context_error(report.text)
    _line("text", report.text)
    _line("chars", report.char_count)
    _line(f"ids ({report.token_count})", report.ids)
    _line("unknown", report.unknown_count)
    _line("decoded", repr(report.decoded))
    _line(
        "hand merge",
        f"{len(report.hand_symbols)} symbols; + specials = {report.hand_token_count}",
    )
    _line("symbols", report.hand_symbols)
    _line("model", "-" if error is None else f"ValueError: {error}")


def _apply_merges(text: str, merges: Sequence[Pair]) -> list[str]:
    symbols = list(text)
    for pair in merges:
        symbols = merge_pair(symbols, pair)
    return symbols


def _print_stage_two() -> None:
    merges = learn_merges(DEMO_TEXTS, 16, min_frequency=2)
    print(f"stage 2 | adjacent-pair merges ({len(merges)})")
    _line("corpus", f"{len(DEMO_TEXTS)} short lines")
    for rank, pair in enumerate(merges, start=1):
        print(f"{rank:>2}. {pair[0]!r} + {pair[1]!r} -> {pair[0] + pair[1]!r}")

    for text in (ENGLISH_SAMPLE, CHINESE_SAMPLE):
        symbols = _apply_merges(text, merges)
        print()
        _line("text", text)
        _line(f"symbols ({len(symbols)})", symbols)


def _load_training_texts() -> list[str]:
    texts: list[str] = []
    for name in ("english.txt", "chinese.txt"):
        lines = (SAMPLES_DIR / name).read_text(encoding="utf-8").splitlines()
        texts.extend(lines)
    return texts


def _print_stage_three() -> None:
    texts = _load_training_texts()
    tokenizer = BPETokenizer.train(texts, 512, min_frequency=2)
    print("stage 3 | vocabulary")
    _line("corpus", f"{len(texts)} lines")
    _line("vocab size", tokenizer.vocab_size)
    _line("alphabet", len(tokenizer.initial_tokens))
    _line("merges", len(tokenizer.merges))
    _line("specials", tokenizer.special_tokens)

    print("first merges:")
    for rank, pair in enumerate(tokenizer.merges[:10], start=1):
        print(f"{rank:>2}. {pair[0]!r} + {pair[1]!r} -> {pair[0] + pair[1]!r}")

    print("first vocabulary:")
    for token_id, token in enumerate(tokenizer.vocabulary[:10]):
        print(f"{token_id:>2}. {token!r}")

    token_to_id = {
        token: token_id for token_id, token in enumerate(tokenizer.vocabulary)
    }
    for text in (ENGLISH_SAMPLE, CHINESE_SAMPLE):
        symbols = _apply_merges(text, tokenizer.merges)
        ids = [token_to_id.get(piece, tokenizer.unk_id) for piece in symbols]
        print()
        _line("text", text)
        _line(f"symbols ({len(symbols)})", symbols)
        _line(f"ids ({len(ids)})", ids)


def _print_stage_four() -> None:
    texts = _load_training_texts()
    tokenizer = BPETokenizer.train(texts, 512, min_frequency=2)
    print("stage 4 | encode/decode/save/load")
    _line("vocab size", tokenizer.vocab_size)

    for text in (ENGLISH_SAMPLE, CHINESE_SAMPLE):
        ids = tokenizer.encode(text, add_bos=True, add_eos=True)
        decoded = tokenizer.decode(ids)
        print()
        _line("text", text)
        _line(f"ids ({len(ids)})", ids)
        _line("decoded", repr(decoded))
        _line("round trip", decoded == text)

    unknown = "猫🦊"
    ids = tokenizer.encode(unknown, add_bos=True, add_eos=True)
    print()
    _line("unknown text", unknown)
    _line(f"ids ({len(ids)})", ids)
    _line("decoded", repr(tokenizer.decode(ids)))
    _line(
        "keep specials",
        repr(tokenizer.decode(ids, skip_special_tokens=False)),
    )

    path = Path(__file__).resolve().parents[1] / "artifacts" / "tokenizer.json"
    tokenizer.save(path)
    loaded = BPETokenizer.load(path)
    print()
    _line("saved", "ch02/end/artifacts/tokenizer.json")
    _line("loaded vocab", loaded.vocab_size)
    _line(
        "same encode",
        loaded.encode(ENGLISH_SAMPLE, add_bos=True, add_eos=True)
        == tokenizer.encode(ENGLISH_SAMPLE, add_bos=True, add_eos=True),
    )


def _report_items() -> list[tuple[str, str]]:
    items = [
        ("英文样例", ENGLISH_SAMPLE),
        ("中文样例", CHINESE_SAMPLE),
    ]
    for index, line in enumerate(
        (SAMPLES_DIR / "heldout_english.txt").read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        items.append((f"英文留出 {index}", line))
    for index, line in enumerate(
        (SAMPLES_DIR / "heldout_chinese.txt").read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        items.append((f"中文留出 {index}", line))
    return items


def _print_stage_five() -> None:
    tokenizer = BPETokenizer.train(_load_training_texts(), 512, min_frequency=2)
    print("stage 5 | linked-list encode")
    _line("vocab size", tokenizer.vocab_size)
    _line("merges", len(tokenizer.merges))

    for text in (ENGLISH_SAMPLE, CHINESE_SAMPLE):
        ids = tokenizer.encode(text)
        naive_ids = tokenizer.encode_naive(text)
        print()
        _line("text", text)
        _line(f"ids ({len(ids)})", ids)
        _line("same as naive", ids == naive_ids)


def _print_stage_six() -> None:
    tokenizer = BPETokenizer.train(_load_training_texts(), 512, min_frequency=2)
    rows = build_report(tokenizer, _report_items())
    print("stage 6 | tokenizer metrics")
    _line("vocab size", tokenizer.vocab_size)
    for row in rows:
        _line(
            row.label,
            f"chars={row.chars} tokens={row.tokens} "
            f"ratio={row.ratio:.2f} unk={row.unknowns}",
        )


def _print_stage_seven() -> None:
    tokenizer = BPETokenizer.train(_load_training_texts(), 512, min_frequency=2)
    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=16,
        n_layers=2,
        n_heads=2,
        d_ff=32,
        max_seq_len=16,
    )
    model = TinyGPT(config, generator=torch.Generator().manual_seed(7))
    path = Path(__file__).resolve().parents[1] / "artifacts" / "tokenizer.json"
    tokenizer.save(path)
    loaded = BPETokenizer.load(path)

    print("stage 7 | tokenizer + model")
    _line("vocab size", tokenizer.vocab_size)
    _line("parameters", sum(parameter.numel() for parameter in model.parameters()))
    _line(
        "config",
        f"d_model={config.d_model} n_layers={config.n_layers} "
        f"n_heads={config.n_heads} d_ff={config.d_ff} "
        f"max_seq_len={config.max_seq_len}",
    )

    same_after_reload = True
    for text in (ENGLISH_SAMPLE, CHINESE_SAMPLE):
        ids = tokenizer.encode(text)
        logits = model.forward(torch.tensor([ids]))
        argmax = int(logits[0, -1].argmax())
        reloaded_ids = loaded.encode(text)
        reloaded_logits = model.forward(torch.tensor([reloaded_ids]))
        same_after_reload = same_after_reload and torch.equal(
            logits, reloaded_logits
        )

        print()
        _line("text", text)
        _line(f"ids ({len(ids)})", ids)
        _line(
            "tokens",
            [tokenizer.vocabulary[token_id] for token_id in ids],
        )
        _line("logits shape", tuple(logits.shape))
        _line("argmax", argmax)
        _line("token", repr(tokenizer.vocabulary[argmax]))

    print()
    _line("reload match", same_after_reload)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, default=1)
    args = parser.parse_args()

    if args.stage not in (1, 2, 3, 4, 5, 6, 7):
        parser.error("only --stage 1 to 7 are implemented")

    if args.stage == 7:
        _print_stage_seven()
        return
    if args.stage == 6:
        _print_stage_six()
        return
    if args.stage == 5:
        _print_stage_five()
        return
    if args.stage == 4:
        _print_stage_four()
        return
    if args.stage == 3:
        _print_stage_three()
        return
    if args.stage == 2:
        _print_stage_two()
        return

    print("stage 1 | character baseline + hand merge")
    for text in (ENGLISH_SAMPLE, CHINESE_SAMPLE):
        print()
        _print_report(build_baseline_report(text))


if __name__ == "__main__":
    main()
