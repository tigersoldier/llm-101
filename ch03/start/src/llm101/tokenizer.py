"""BPE tokenizer (chapter 2).

The five members used by the rest of the course are ``encode``, ``decode``,
``vocab_size``, ``bos_id`` and ``eos_id``. Section 2.2 implements the merge
helpers; section 2.3 implements vocabulary construction and training. Encoding,
decoding and persistence arrive in section 2.4; section 2.5 replaces the scan
encoder with a doubly linked list and a min-heap.
"""

from __future__ import annotations

import heapq
import json
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

Pair = tuple[str, str]
SPECIAL_TOKENS = ("<unk>", "<bos>", "<eos>")
UNKNOWN_TOKEN, BOS_TOKEN, EOS_TOKEN = SPECIAL_TOKENS
_UNKNOWN_SYMBOL = "\0"
_FORMAT_VERSION = 1


def merge_pair(symbols: Sequence[str], pair: Pair) -> list[str]:
    """Merge non-overlapping occurrences of ``pair`` from left to right."""
    left, right = pair
    merged: list[str] = []
    index = 0
    while index < len(symbols):
        if (
            index + 1 < len(symbols)
            and symbols[index] == left
            and symbols[index + 1] == right
        ):
            merged.append(left + right)
            index += 2
        else:
            merged.append(symbols[index])
            index += 1
    return merged


def count_pairs(sequences: Iterable[Sequence[str]]) -> Counter[Pair]:
    """Count adjacent symbol pairs within each sequence."""
    counts: Counter[Pair] = Counter()
    for sequence in sequences:
        counts.update(pairwise(sequence))
    return counts


def learn_merges(
    texts: Iterable[str],
    num_merges: int,
    *,
    min_frequency: int = 2,
) -> list[Pair]:
    """Learn up to ``num_merges`` pairs, most frequent first.

    Ties are broken by the lexicographic order of ``(left, right)``, so the
    same corpus always produces the same merge list.
    """
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")
    if min_frequency < 1:
        raise ValueError("min_frequency must be positive")

    sequences = [list(text) for text in texts]
    if not sequences or not any(sequences):
        raise ValueError("cannot learn merges without non-empty texts")

    merges: list[Pair] = []
    for _ in range(num_merges):
        counts = count_pairs(sequences)
        if not counts:
            break
        best_pair, frequency = min(
            counts.items(),
            key=lambda item: (-item[1], item[0]),
        )
        if frequency < min_frequency:
            break
        merges.append(best_pair)
        sequences = [merge_pair(sequence, best_pair) for sequence in sequences]
    return merges


class _SymbolNode:
    """One symbol node in the doubly linked list."""

    __slots__ = ("alive", "next", "node_id", "prev", "value", "version")

    def __init__(self, value: str, node_id: int) -> None:
        self.value = value
        self.prev: _SymbolNode | None = None
        self.next: _SymbolNode | None = None
        self.alive: bool = True
        self.version: int = 0
        self.node_id: int = node_id


def _push_candidate(
    heap: list[tuple[int, int, int, int, int]],
    left: _SymbolNode | None,
    ranks: dict[Pair, int],
) -> None:
    """Push one live adjacent pair if it has a known merge rank."""
    if left is None or not left.alive:
        return
    right = left.next
    if right is None or not right.alive:
        return
    rank = ranks.get((left.value, right.value))
    if rank is None:
        return
    heapq.heappush(
        heap,
        (rank, left.node_id, left.version, right.node_id, right.version),
    )


def _merge_by_rank(symbols: Sequence[str], ranks: dict[Pair, int]) -> list[str]:
    """Apply ranked BPE merges with a doubly linked list and a min-heap."""
    count = len(symbols)
    if count < 2 or not ranks:
        return list(symbols)

    nodes = [_SymbolNode(value, node_id) for node_id, value in enumerate(symbols)]
    for index, node in enumerate(nodes):
        if index > 0:
            node.prev = nodes[index - 1]
        if index + 1 < count:
            node.next = nodes[index + 1]

    heap: list[tuple[int, int, int, int, int]] = []
    for index in range(count - 1):
        _push_candidate(heap, nodes[index], ranks)

    while heap:
        rank, left_id, left_version, right_id, right_version = heapq.heappop(heap)
        left = nodes[left_id]
        right = nodes[right_id]
        if (
            not left.alive
            or not right.alive
            or left.next is not right
            or left.version != left_version
            or right.version != right_version
            or ranks.get((left.value, right.value)) != rank
        ):
            continue

        left.value += right.value
        left.version += 1
        right.alive = False
        right.version += 1
        left.next = right.next
        if left.next is not None:
            left.next.prev = left

        _push_candidate(heap, left.prev, ranks)
        _push_candidate(heap, left, ranks)

    merged: list[str] = []
    node: _SymbolNode | None = nodes[0]
    while node is not None:
        if node.alive:
            merged.append(node.value)
        node = node.next
    return merged


class BPETokenizer:
    """BPE tokenizer with three special tokens and a JSON save format."""

    def __init__(
        self,
        initial_tokens: Sequence[str],
        merges: Sequence[Pair],
        *,
        special_tokens: Sequence[str] = SPECIAL_TOKENS,
    ) -> None:
        special_tokens = tuple(special_tokens)
        initial_tokens = tuple(initial_tokens)
        merges = tuple((left, right) for left, right in merges)

        if len(set(special_tokens)) != len(special_tokens):
            raise ValueError("special_tokens must be unique")
        if any(not token for token in special_tokens):
            raise ValueError("special tokens cannot be empty")
        required = {UNKNOWN_TOKEN, BOS_TOKEN, EOS_TOKEN}
        if not required.issubset(special_tokens):
            raise ValueError(f"special_tokens must include {sorted(required)}")
        if len(set(initial_tokens)) != len(initial_tokens):
            raise ValueError("initial_tokens must be unique")
        if any(not token for token in initial_tokens):
            raise ValueError("initial tokens cannot be empty")
        if set(initial_tokens) & set(special_tokens):
            raise ValueError("initial tokens cannot collide with special tokens")
        if _UNKNOWN_SYMBOL in special_tokens or _UNKNOWN_SYMBOL in initial_tokens:
            raise ValueError("the reserved NUL symbol cannot be a vocabulary token")

        vocabulary = list(special_tokens) + list(initial_tokens)
        known_tokens = set(vocabulary)
        special_set = set(special_tokens)
        for left, right in merges:
            if not left or not right:
                raise ValueError("merge pairs cannot contain empty tokens")
            if left not in known_tokens or right not in known_tokens:
                raise ValueError(
                    f"merge references an unknown token: {(left, right)!r}"
                )
            merged = left + right
            if merged in special_set:
                raise ValueError("a BPE merge cannot create a special token")
            known_tokens.add(merged)
            if merged not in vocabulary:
                vocabulary.append(merged)

        self.special_tokens = special_tokens
        self.initial_tokens = initial_tokens
        self.merges = merges
        self._vocabulary = tuple(vocabulary)
        self._token_to_id = {
            token: index for index, token in enumerate(vocabulary)
        }
        merge_ranks: dict[Pair, int] = {}
        for rank, pair in enumerate(merges):
            # Keep the earliest rank for a repeated pair, matching the merge
            # order used by ``encode_naive``.
            merge_ranks.setdefault(pair, rank)
        self._merge_ranks = merge_ranks

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int,
        *,
        special_tokens: Sequence[str] = SPECIAL_TOKENS,
        min_frequency: int = 2,
    ) -> BPETokenizer:
        """Learn a vocabulary from ``texts`` and return a tokenizer."""
        if vocab_size < 1:
            raise ValueError("vocab_size must be positive")
        if min_frequency < 1:
            raise ValueError("min_frequency must be positive")

        materialized = list(texts)
        if not materialized or not any(materialized):
            raise ValueError("cannot train without non-empty texts")
        joined = "".join(materialized)
        if _UNKNOWN_SYMBOL in joined:
            raise ValueError("training texts cannot contain the reserved NUL symbol")
        alphabet = sorted(set(joined))
        special_tokens = tuple(special_tokens)
        minimum_size = len(special_tokens) + len(alphabet)
        if vocab_size < minimum_size:
            raise ValueError(
                f"vocab_size={vocab_size} is too small for the observed alphabet; "
                f"need at least {minimum_size}"
            )

        merges = learn_merges(
            materialized,
            vocab_size - minimum_size,
            min_frequency=min_frequency,
        )
        return cls(
            initial_tokens=tuple(alphabet),
            merges=merges,
            special_tokens=special_tokens,
        )

    @property
    def vocabulary(self) -> tuple[str, ...]:
        """Tokens ordered by their integer ids."""
        return self._vocabulary

    @property
    def vocab_size(self) -> int:
        """Number of entries in the vocabulary."""
        return len(self._vocabulary)

    @property
    def unk_id(self) -> int:
        """Id of the ``<unk>`` token."""
        return self._token_to_id[UNKNOWN_TOKEN]

    @property
    def bos_id(self) -> int:
        """Id of the ``<bos>`` token."""
        return self._token_to_id[BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        """Id of the ``<eos>`` token."""
        return self._token_to_id[EOS_TOKEN]

    def _prepare_symbols(self, text: str) -> list[str]:
        """Validate text and replace unknown code points with the NUL sentinel."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if _UNKNOWN_SYMBOL in text:
            raise ValueError("text contains the reserved NUL symbol")

        initial = set(self.initial_tokens)
        return [
            character if character in initial else _UNKNOWN_SYMBOL
            for character in text
        ]

    def _lookup_ids(
        self,
        symbols: Sequence[str],
        *,
        add_bos: bool,
        add_eos: bool,
    ) -> list[int]:
        ids = [self._token_to_id.get(piece, self.unk_id) for piece in symbols]
        if add_bos:
            ids.insert(0, self.bos_id)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def encode_naive(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        """Reference scan encoder kept only to check the linked-list version."""
        symbols = self._prepare_symbols(text)
        for pair in self.merges:
            symbols = merge_pair(symbols, pair)
        return self._lookup_ids(symbols, add_bos=add_bos, add_eos=add_eos)

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        """Encode text with the linked-list merge implementation."""
        symbols = self._prepare_symbols(text)
        merged = _merge_by_rank(symbols, self._merge_ranks)
        return self._lookup_ids(merged, add_bos=add_bos, add_eos=add_eos)

    def decode(
        self,
        ids: Sequence[int],
        *,
        skip_special_tokens: bool = True,
    ) -> str:
        """Decode ids to text, dropping special tokens by default."""
        pieces: list[str] = []
        special_tokens = set(self.special_tokens)
        for token_id in ids:
            if token_id < 0 or token_id >= self.vocab_size:
                raise ValueError(f"token id out of range: {token_id}")
            token = self._vocabulary[token_id]
            if skip_special_tokens and token in special_tokens:
                continue
            pieces.append(token)
        return "".join(pieces)

    def save(self, path: str | Path) -> None:
        """Save the tokenizer ingredients as UTF-8 JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": _FORMAT_VERSION,
            "special_tokens": list(self.special_tokens),
            "initial_tokens": list(self.initial_tokens),
            "merges": [list(pair) for pair in self.merges],
        }
        target.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> BPETokenizer:
        """Load a tokenizer saved by :meth:`save`."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format_version") != _FORMAT_VERSION:
            raise ValueError("unsupported BPE tokenizer format version")
        return cls(
            initial_tokens=tuple(payload["initial_tokens"]),
            merges=tuple(tuple(pair) for pair in payload["merges"]),
            special_tokens=tuple(payload["special_tokens"]),
        )


@dataclass(frozen=True)
class ReportRow:
    """One row of a tokenizer evaluation report."""

    label: str
    chars: int
    tokens: int
    ratio: float
    unknowns: int


def token_count(tokenizer: BPETokenizer, text: str) -> int:
    """Number of ids for ``text``, excluding BOS/EOS."""
    return len(tokenizer.encode(text))


def compression_ratio(tokenizer: BPETokenizer, text: str) -> float:
    """Average number of code points per token; text must be non-empty."""
    if not text:
        raise ValueError("compression_ratio requires non-empty text")
    return len(text) / token_count(tokenizer, text)


def unknown_count(tokenizer: BPETokenizer, text: str) -> int:
    """Number of ids equal to the tokenizer's unknown id."""
    return sum(1 for token_id in tokenizer.encode(text) if token_id == tokenizer.unk_id)


def build_report(
    tokenizer: BPETokenizer,
    items: Iterable[tuple[str, str]],
) -> list[ReportRow]:
    """Build report rows from ``(label, text)`` pairs."""
    rows: list[ReportRow] = []
    for label, text in items:
        ids = tokenizer.encode(text)
        tokens = len(ids)
        rows.append(
            ReportRow(
                label=label,
                chars=len(text),
                tokens=tokens,
                ratio=len(text) / tokens,
                unknowns=sum(
                    1 for token_id in ids if token_id == tokenizer.unk_id
                ),
            )
        )
    return rows
