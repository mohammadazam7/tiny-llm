"""How repetitive a sample is.

A model can reach a good loss and still loop when sampled: greedy decoding (temperature
0) tends to fall into a phrase it repeats until the token budget runs out. Two numbers
on word n-grams make that visible without reading the sample:

- distinct-n is the number of different n-grams over the number of n-grams. 1.0 means
  no n-gram occurs twice.
- repeat-n is the share of n-grams that already occurred earlier in the same text. A
  sample stuck in a loop has repeat-n near 1.

Words are whitespace-separated tokens, so punctuation stays attached; the numbers are
for comparing samples with each other and with real text, not absolute measures.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Diversity:
    words: int
    distinct: float
    repeated: float
    n: int


def _ngrams(text: str, n: int) -> list[tuple[str, ...]]:
    if n < 1:
        raise ValueError("n must be at least 1")
    words = text.split()
    return [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]


def diversity(text: str, n: int = 3) -> Diversity:
    """distinct-n and repeat-n of ``text`` over word n-grams."""
    grams = _ngrams(text, n)
    if not grams:
        raise ValueError(f"the text has fewer than {n} words")
    seen: set[tuple[str, ...]] = set()
    repeats = 0
    for gram in grams:
        if gram in seen:
            repeats += 1
        seen.add(gram)
    return Diversity(len(text.split()), len(seen) / len(grams), repeats / len(grams), n)


def format_diversity(d: Diversity) -> str:
    return (
        f"{d.words} words, distinct-{d.n} {d.distinct:.2f}, "
        f"{d.repeated:.0%} of {d.n}-word sequences repeat an earlier one"
    )
