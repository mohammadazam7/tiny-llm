"""How well does a trained model predict a text it has not seen?

``evaluate`` samples batches from the held-out split, which is right for comparing runs
during training. To score one particular text (another play, a modern article, the
model's own output) every token should count exactly once. This splits the text into
windows of the model's context and sums the loss over every predicted token, so the
result does not depend on a random sample.

Each window starts fresh, so its first tokens are predicted with little context and the
score is slightly worse than with a sliding window; it is the same for every text, so
texts stay comparable with each other.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from tiny_llm.model import TinyLM
from tiny_llm.tokenizer import Tokenizer


class ScoreError(ValueError):
    """The text cannot be scored."""


@dataclass(frozen=True)
class Score:
    characters: int
    tokens: int
    predicted: int  # tokens that were predicted: every token but the first of each window
    nats_per_token: float

    @property
    def perplexity(self) -> float:
        return math.exp(self.nats_per_token)

    @property
    def bits_per_character(self) -> float:
        return self.nats_per_token * self.predicted / math.log(2) / self.characters


def score(model: TinyLM, tokenizer: Tokenizer, text: str) -> Score:
    ids = tokenizer.encode(text)
    if len(ids) < 2:
        raise ScoreError("the text needs at least two tokens")
    if max(ids) >= model.config.vocab_size:
        raise ScoreError("the tokenizer does not belong to this model")
    tokens = torch.tensor(ids, dtype=torch.long)
    window = model.config.context + 1  # context inputs and the target after the last one
    total, predicted = 0.0, 0
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for start in range(0, len(ids) - 1, window - 1):
            chunk = tokens[start : start + window]
            if len(chunk) < 2:
                break
            logits = model(chunk[:-1].unsqueeze(0))[0]
            total += float(F.cross_entropy(logits, chunk[1:], reduction="sum"))
            predicted += len(chunk) - 1
    model.train(was_training)
    return Score(len(text), len(ids), predicted, total / predicted)


def format_score(name: str, result: Score) -> str:
    return (
        f"{name}: {result.characters:,} characters, {result.tokens:,} tokens; "
        f"{result.nats_per_token:.3f} nats per token, perplexity {result.perplexity:.1f}, "
        f"{result.bits_per_character:.2f} bits per character"
    )
