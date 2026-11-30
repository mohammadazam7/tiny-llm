"""Put several training runs side by side.

``tiny-llm train`` writes ``log.json`` into its run folder: the model and training
settings, the data it used, and the loss at every evaluation. This module reads those
logs and reduces each run to the few numbers a comparison needs.

The number to compare is the best validation loss, not the last one: a model that has
started to memorise is at its best somewhere in the middle of its run, and comparing
last values would punish it for being trained past that point. The step of the best
value and the gap between training and validation loss at the end say whether that
happened.

Runs are only comparable when they saw the same data. ``summaries`` refuses a set of
runs whose corpus, vocabulary or split differ, because their losses are per token of
different tokenisations.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

LOG = "log.json"


class CompareError(ValueError):
    """The runs cannot be read or do not belong in one table."""


@dataclass(frozen=True)
class RunSummary:
    name: str
    layers: int
    heads: int
    width: int
    dropout: float
    parameters: int
    steps: int  # the last step that was evaluated
    best_validation: float
    best_step: int
    final_training: float
    final_validation: float
    bits_per_character: float  # the best validation loss, per character of held-out text

    @property
    def gap(self) -> float:
        """Validation loss minus training loss at the end. Large means memorising.

        The training loss in the log is the mean over training steps, so with dropout
        it is measured with dropout on and the gap understates how well the training
        text has been learned. Compare gaps only between runs with the same dropout."""
        return self.final_validation - self.final_training

    @property
    def past_its_best(self) -> bool:
        """The best evaluation was not the last one."""
        return self.best_step < self.steps


def summarise(run: Path) -> tuple[RunSummary, dict[str, object]]:
    """The summary of one run folder and the data description it was trained on."""
    path = run / LOG
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        model, data, rows = record["model"], record["data"], record["log"]
        if not rows:
            raise CompareError(f"{path} holds no evaluations")
        best = min(rows, key=lambda row: (row["validation_loss"], row["step"]))
        last = rows[-1]
        tokens_per_character = data["validation_tokens"] / data["validation_characters"]
        summary = RunSummary(
            name=run.name,
            layers=int(model["layers"]),
            heads=int(model["heads"]),
            width=int(model["width"]),
            dropout=float(model["dropout"]),
            parameters=int(record["parameters"]),
            steps=int(last["step"]),
            best_validation=float(best["validation_loss"]),
            best_step=int(best["step"]),
            final_training=float(last["train_loss"]),
            final_validation=float(last["validation_loss"]),
            bits_per_character=float(best["validation_loss"]) / math.log(2) * tokens_per_character,
        )
    except FileNotFoundError:
        raise CompareError(f"no {LOG} in {run}; is it a folder written by train?") from None
    except (json.JSONDecodeError, KeyError, TypeError, ZeroDivisionError) as err:
        raise CompareError(f"{path} is not a training log: {err!r}") from None
    return summary, dict(data)


def curve(run: Path) -> tuple[str, tuple[int, ...], tuple[float, ...]]:
    """The run's name with the step and validation loss of every evaluation."""
    path = run / LOG
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))["log"]
        steps = tuple(int(row["step"]) for row in rows)
        losses = tuple(float(row["validation_loss"]) for row in rows)
    except FileNotFoundError:
        raise CompareError(f"no {LOG} in {run}; is it a folder written by train?") from None
    except (json.JSONDecodeError, KeyError, TypeError) as err:
        raise CompareError(f"{path} is not a training log: {err!r}") from None
    return run.name, steps, losses


def summaries(runs: Sequence[Path]) -> list[RunSummary]:
    """One summary per run, smallest model first, after checking they share their data."""
    if not runs:
        raise CompareError("give at least one run folder")
    read = [summarise(run) for run in runs]
    first_name, first_data = read[0][0].name, read[0][1]
    for summary, data in read[1:]:
        if data != first_data:
            differing = sorted(
                key for key in {*data, *first_data} if data.get(key) != first_data.get(key)
            )
            raise CompareError(
                f"{summary.name} and {first_name} were trained on different data "
                f"({', '.join(differing)} differ), so their losses are not comparable"
            )
    return sorted((s for s, _ in read), key=lambda s: (s.parameters, s.dropout, s.name))


def format_table(rows: Sequence[RunSummary]) -> str:
    """A Markdown table, with the best run on validation loss marked."""
    best = min(rows, key=lambda r: r.best_validation)
    lines = [
        "| Run | Layers x width | Dropout | Parameters | Best validation | at step "
        "| Bits per character | Final training | Final gap |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        mark = " (best)" if r is best and len(rows) > 1 else ""
        of = f"{r.best_step:,} of {r.steps:,}"
        lines.append(
            f"| {r.name}{mark} | {r.layers} x {r.width} | {r.dropout:g} | {r.parameters:,} "
            f"| {r.best_validation:.3f} | {of} | {r.bits_per_character:.2f} "
            f"| {r.final_training:.3f} | {r.gap:+.3f} |"
        )
    return "\n".join(lines)
