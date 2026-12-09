"""Generate text from a trained model, one token at a time.

At each step the model gives a score for every token. Three knobs decide how a token is
picked from those scores:

- temperature divides the scores before the softmax. Below 1 the likely tokens become
  likelier and the text safer; above 1 the distribution flattens and the text gets
  stranger. 0 always takes the most likely token.
- top-k keeps only the k highest-scoring tokens.
- top-p (nucleus) keeps the smallest set of tokens whose probabilities sum to at least
  p, so the cut adapts: few tokens when the model is sure, many when it is not.

A repetition penalty works before all three: every token that occurred in the last
``penalty_window`` tokens has its score pushed down, divided by the penalty when
positive and multiplied when negative, as in the CTRL paper. It is the usual fix for
greedy decoding falling into a loop. Tokens here are byte-pair pieces, so common pieces
such as a space before a short word get penalised too; keep the penalty small.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from tiny_llm.model import TinyLM


def filter_logits(logits: Tensor, top_k: int | None = None, top_p: float | None = None) -> Tensor:
    """Set the scores of excluded tokens to minus infinity. ``logits`` has shape (V,)."""
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be at least 1")
    if top_p is not None and not 0 < top_p <= 1:
        raise ValueError("top_p must be above 0 and at most 1")
    out = logits.clone()
    if top_k is not None and top_k < out.numel():
        kth = torch.topk(out, top_k).values[-1]
        out[out < kth] = float("-inf")
    if top_p is not None and top_p < 1:
        ordered, order = torch.sort(out, descending=True)
        cumulative = torch.softmax(ordered, dim=-1).cumsum(dim=-1)
        # Drop a token when the tokens before it already reach p; the first always stays.
        drop = cumulative - torch.softmax(ordered, dim=-1) >= top_p
        out[order[drop]] = float("-inf")
    return out


def penalize(logits: Tensor, recent: Sequence[int], penalty: float) -> Tensor:
    """Push down the scores of the tokens in ``recent``. 1.0 changes nothing."""
    if penalty < 1:
        raise ValueError("the repetition penalty must be at least 1")
    out = logits.clone()
    if penalty == 1 or not recent:
        return out
    seen = torch.tensor(sorted(set(recent)), dtype=torch.long)
    scores = out[seen]
    out[seen] = torch.where(scores > 0, scores / penalty, scores * penalty)
    return out


@torch.no_grad()
def generate(
    model: TinyLM,
    prompt: Sequence[int],
    max_new_tokens: int,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    repetition_penalty: float = 1.0,
    penalty_window: int = 64,
    generator: torch.Generator | None = None,
) -> list[int]:
    """The prompt followed by ``max_new_tokens`` sampled tokens."""
    if not prompt:
        raise ValueError("the prompt needs at least one token")
    if temperature < 0:
        raise ValueError("temperature cannot be negative")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens cannot be negative")
    if repetition_penalty < 1:
        raise ValueError("the repetition penalty must be at least 1")
    if penalty_window < 1:
        raise ValueError("the penalty window must be at least 1 token")
    was_training = model.training
    model.eval()
    tokens = list(prompt)
    for _ in range(max_new_tokens):
        # The model only sees its context; older tokens fall off the left edge.
        window = torch.tensor([tokens[-model.config.context :]], dtype=torch.long)
        logits = model(window)[0, -1]
        if repetition_penalty != 1:
            logits = penalize(logits, tokens[-penalty_window:], repetition_penalty)
        if temperature == 0:
            tokens.append(int(logits.argmax()))
            continue
        filtered = filter_logits(logits / temperature, top_k, top_p)
        choice = torch.multinomial(torch.softmax(filtered, dim=-1), 1, generator=generator)
        tokens.append(int(choice))
    model.train(was_training)
    return tokens
