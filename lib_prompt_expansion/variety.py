"""Variety: the pictures of one prompt in a job differ from each other.

A job writes every prompt on a seed of its own, but the seeds change the wording far more than the choices: one
request written eight times gives eight green trams on route 14. With Variety above 0, each further text of the same
request is steered away from the content words its siblings (the texts of that request written before it in the
job) have already used. The first text of a request keeps the writer's usual choices.

What can be steered (decided once per tokenizer):

- a word start with at least three letters (Qwen's BPE marks a word start with a leading space), unless it is a
  function word ("the", "with", "very", ...);
- the first digit of a number (Qwen writes digits one token each), so route 14 can become route 7.

Never steered: tokens inside a word (spelling stays safe); word starts of the row's own prompt (the instruction and
the request), so the user's own words, quoted lettering and the instruction's format words stay as they are; and the
digits of the request itself ("route 42" typed by the user stays 42). The instruction's digits (a preset's "about 130
words", Magic Prompt's "Aspect ratio: 1:1") are not protected: protecting them would leave 1, 3 and 0 unsteered.

The penalty is strength x LOGITS x f(n), taken off a token's logit, where n is the number of siblings that wrote it.
"""

from collections import Counter
from dataclasses import dataclass, field
from typing import Hashable, Optional

import torch

LOGITS = 3.0  # the penalty at strength 1 for a word one sibling used, in logits (set by the calibration)
CURVE = (0.0, 1.0, 1.5, 2.0)  # f(n) for n = 0, 1, 2, and 3 or more siblings

FUNCTION_WORDS = frozenset(
    """
    a an the this that these those there here some any each every all both either neither no not nor none
    of in on at to by for with without within from into onto upon over under above below across along around
    behind beside besides between beyond near off out up down through throughout toward towards past via
    about after before during until since while against among amid
    and or but so yet if then than as because though although whereas unless whether
    is are was were be been being am do does did done has have had having will would shall should can could
    may might must
    it its it's he him his she her hers they them their theirs we us our ours you your yours i me my mine
    who whom whose which what where when why how
    very quite rather slightly somewhat just only also too even still almost nearly mostly partly fully
    more most less least much many few several other another such same own
    one
    like onto per etc
    """.split()
)


def _byte_decoder() -> dict[str, int]:
    """GPT-2's byte-level BPE alphabet (as Qwen uses it), from its printable characters back to bytes."""
    printable = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    codes = printable[:]
    extra = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            codes.append(256 + extra)
            extra += 1
    return {chr(code): byte for byte, code in zip(printable, codes)}


_BYTES = _byte_decoder()


def token_text(piece: str) -> Optional[str]:
    """The text of a vocabulary entry as the tokenizer stores it, or None when it is not a whole piece of UTF-8."""
    if piece.startswith("▁"):  # SentencePiece's word start
        return " " + piece[1:].replace("▁", " ")
    try:
        return bytes(_BYTES[char] for char in piece).decode("utf-8")
    except (KeyError, UnicodeDecodeError):
        return None


@dataclass
class Table:
    """Which token ids can be steered: word starts (`word`) and digits (`digit`, steered only as a number's first)."""

    word: torch.Tensor  # bool (vocabulary,)
    digit: torch.Tensor  # bool (vocabulary,)
    _on: dict = field(default_factory=dict)

    @property
    def size(self) -> int:
        return int(self.word.numel())

    def on(self, device) -> tuple[torch.Tensor, torch.Tensor]:
        key = str(device)
        if key not in self._on:
            self._on[key] = (self.word.to(device), self.digit.to(device))
        return self._on[key]


def build_table(pieces: list, size: int) -> Table:
    """pieces[i]: the stored text of token i (None for ids without one); size: the model's vocabulary size."""
    word = torch.zeros(size, dtype=torch.bool)
    digit = torch.zeros(size, dtype=torch.bool)
    for index, piece in enumerate(pieces[:size]):
        if not piece:
            continue
        text = token_text(piece)
        if text is None:
            continue
        if len(text) == 1 and text.isdigit() and text.isascii():
            digit[index] = True
        elif text.startswith(" ") and sum(char.isalpha() for char in text) >= 3 and text.strip().lower() not in FUNCTION_WORDS:
            word[index] = True
    return Table(word, digit)


_tables: dict = {}  # id(tokenizer) -> (tokenizer, size, Table); the tokenizer is held so that its id stays its own


def table_for(tokenizer, size: int) -> Table:
    """The table of a Hugging Face tokenizer, built once."""
    held = _tables.get(id(tokenizer))
    if held is not None and held[0] is tokenizer and held[1] == size:
        return held[2]
    try:
        pieces = tokenizer.convert_ids_to_tokens(list(range(size)))
    except Exception:  # noqa: BLE001 - ids past the tokenizer's own vocabulary (padding rows of the head)
        known = len(tokenizer)
        pieces = tokenizer.convert_ids_to_tokens(list(range(min(known, size)))) + [None] * max(0, size - known)
    table = build_table(list(pieces), size)
    _tables[id(tokenizer)] = (tokenizer, size, table)
    return table


def curve(counts: torch.Tensor) -> torch.Tensor:
    """f(n) for a tensor of sibling counts."""
    values = torch.tensor(CURVE, dtype=torch.float32, device=counts.device)
    return values[counts.clamp(max=len(CURVE) - 1).long()]


def step(n: int, more: int) -> float:
    """f(n + more) - f(n): what `more` further siblings add to a token's penalty."""
    top = len(CURVE) - 1
    return CURVE[min(n + more, top)] - CURVE[min(n, top)]


class Siblings:
    """What the texts of a job have written so far, by request group. Shared by the passes and calls of one stage
    (Magic Prompt's briefs and their second tries). Each finished text adds the set of tokens it was steered by."""

    def __init__(self, strength: float):
        self.strength = float(strength)
        self.counts: dict[Hashable, Counter] = {}

    def add(self, group: Hashable, marked) -> None:
        self.counts.setdefault(group, Counter()).update(set(marked))

    def before(self, group: Hashable) -> Counter:
        return Counter(self.counts.get(group, ()))


@dataclass
class PassVariety:
    """Variety for one batched pass: the strength, the table, each row's group, and per row what its siblings of
    earlier passes wrote (token -> number of siblings)."""

    strength: float
    table: Table
    groups: list
    carried: list  # one Counter per row
    keep: Optional[list] = None  # per row, the digit tokens of the request itself, never steered; None = none


def request_digits(encode, request, table: Table) -> set:
    """The digit tokens of a request (Qwen writes each digit as a token of its own, whatever comes before it)."""
    if not isinstance(request, str) or not request:
        return set()
    return {token for token in encode(request) if token < table.size and bool(table.digit[token])}
