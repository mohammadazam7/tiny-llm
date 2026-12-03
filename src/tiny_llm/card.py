"""Write the model card of a run from its own log.

A model card says what a model is, what it was trained on, how well it does and what it
should not be used for. Written by hand it drifts from the run it describes. This one is
generated from ``log.json``, so every number in it is a number the training loop wrote,
and the corpus is identified by its SHA-256 and not only by a file name.

The limits section is derived, not boilerplate: it says the model is past its best when
the log shows validation loss rising, compares the parameter count with the number of
training tokens, and states that the result is one seed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from tiny_llm.compare import LOG, CompareError, summarise
from tiny_llm.train import BEST


def render(run: Path) -> str:
    """The Markdown model card for the run folder ``run``."""
    summary, described = summarise(run)
    data: dict[str, Any] = described
    try:
        record = json.loads((run / LOG).read_text(encoding="utf-8"))
        training = record["training"]
        effective = training["batch_size"] * training["accumulate"]
        lines = [
            f"# Model card: {summary.name}",
            "",
            f"A decoder-only transformer language model with {summary.parameters:,} parameters, "
            f"trained from scratch on {data['source']}.",
            "",
            "## Model",
            "",
            f"- {summary.layers} layers, {summary.heads} heads, width {summary.width}, "
            f"context {record['model']['context']} tokens, dropout {summary.dropout:g}.",
            f"- Byte-pair tokenizer with {data['vocab_size']:,} tokens, "
            "trained on the same corpus.",
            "- Pre-norm blocks, tied input and output embeddings.",
            "",
            "## Data",
            "",
            f"- Source: `{data['source']}`, SHA-256 `{data['source_sha256']}`.",
            f"- {data['train_tokens']:,} training tokens ({data['train_characters']:,} characters) "
            f"and {data['validation_tokens']:,} validation tokens "
            f"({data['validation_characters']:,} characters).",
            f"- The last {data['validation_share']:.0%} of the text is held out; "
            "the split is by position, not at random.",
            "",
            "## Training",
            "",
            f"- {training['steps']:,} steps of AdamW, {effective} sequences per step, "
            f"seed {training['seed']}.",
            f"- Learning rate {training['learning_rate']:g} after "
            f"{training['warmup_steps']} warmup steps, cosine decay to "
            f"{training['final_lr_share']:.0%} of the peak; "
            f"weight decay {training['weight_decay']:g}, gradients clipped at "
            f"{training['grad_clip']:g}.",
            f"- torch {record['torch']} on {record['threads']} CPU threads.",
            "",
            "## Result",
            "",
            f"- Best validation loss {summary.best_validation:.3f} nats per token at step "
            f"{summary.best_step:,} of {summary.steps:,}: perplexity "
            f"{math.exp(summary.best_validation):.1f}, "
            f"{summary.bits_per_character:.2f} bits per character.",
            f"- At the last step: training loss {summary.final_training:.3f}, validation loss "
            f"{summary.final_validation:.3f}.",
            f"- Each evaluation is {training['eval_batches']} batches of validation text.",
            "",
            "## Limits",
            "",
        ]
    except (KeyError, TypeError, ValueError) as err:
        raise CompareError(f"{run / LOG} is not a training log: {err!r}") from None

    if summary.past_its_best:
        worse = summary.final_validation - summary.best_validation
        lines.append(
            "- The saved model is past its best. Validation loss was lowest at step "
            f"{summary.best_step:,} and is {worse:.3f} higher at the end, so the checkpoint "
            "has started to memorise the training text."
        )
        if (run / BEST).is_file():
            lines.append(
                f"- The run folder also holds `{BEST}`, the model as it was at step "
                f"{summary.best_step:,}. That is the one to use: `tiny-llm sample --best`."
            )
        else:
            lines.append(
                f"- The run was trained before `{BEST}` was kept, so the model at step "
                f"{summary.best_step:,} was not saved and only the last step can be sampled."
            )
    else:
        lines.append(
            "- Validation loss was still falling at the last step, so this is not the best "
            "this model could do with more training."
        )
    ratio = summary.parameters / data["train_tokens"]
    lines += [
        f"- {ratio:.1f} parameters per training token. "
        + (
            "With more parameters than tokens the model can memorise the corpus."
            if ratio > 1
            else "The corpus is larger than the model."
        ),
        "- One corpus, one seed, one run. The loss has no interval.",
        "- It has seen one text and nothing else. It continues text in that style and knows "
        "nothing; it is a teaching model, not something to build on.",
    ]
    return "\n".join(lines) + "\n"
