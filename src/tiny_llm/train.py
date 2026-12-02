"""The training loop: AdamW, warmup then cosine decay, clipping, accumulation, and
checkpoints a run can be resumed from exactly.

Everything that makes a run repeatable is seeded and saved: the batch sampler has its own
random generator, evaluation always draws the same batches, and a checkpoint holds the
model, the optimizer, the sampler state and the log. Training 200 steps in one go and
training 100, stopping, and resuming for 100 more give the same weights; a test checks
that bit for bit.
"""

from __future__ import annotations

import math
import os
import shutil
import time
from array import array
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from tiny_llm.model import ModelConfig, TinyLM

CHECKPOINT = "checkpoint.pt"
BEST = "best.pt"  # a copy of the checkpoint at the lowest validation loss so far


class TrainError(ValueError):
    pass


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 2000
    batch_size: int = 32
    learning_rate: float = 1e-3
    final_lr_share: float = 0.1  # the cosine ends at this share of the peak
    warmup_steps: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    accumulate: int = 1  # batches whose gradients are added before one optimizer step
    eval_every: int = 200
    eval_batches: int = 20
    seed: int = 0

    def __post_init__(self) -> None:
        for name in ("steps", "batch_size", "accumulate", "eval_every", "eval_batches"):
            if getattr(self, name) < 1:
                raise TrainError(f"{name} must be at least 1")
        if self.learning_rate <= 0 or self.grad_clip <= 0:
            raise TrainError("learning_rate and grad_clip must be positive")
        if not 0 <= self.final_lr_share <= 1:
            raise TrainError("final_lr_share must be between 0 and 1")
        if not 0 <= self.warmup_steps < self.steps:
            raise TrainError("warmup_steps must be at least 0 and below steps")
        if self.weight_decay < 0:
            raise TrainError("weight_decay cannot be negative")


@dataclass(frozen=True)
class LogRow:
    step: int  # optimizer steps taken so far
    learning_rate: float
    train_loss: float  # mean over the steps since the previous row
    validation_loss: float
    seconds: float  # training time so far, across resumes


def learning_rate(step: int, config: TrainConfig) -> float:
    """The rate for optimizer step ``step`` (counted from 0).

    It rises in a straight line over the warmup, because the first gradients of a fresh
    model are large and point nowhere useful, then follows half a cosine down to
    ``final_lr_share`` of the peak, so the last steps make small, settling updates.
    """
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    progress = (step - config.warmup_steps) / max(1, config.steps - 1 - config.warmup_steps)
    cosine = 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    floor = config.final_lr_share
    return config.learning_rate * (floor + (1 - floor) * cosine)


def parameter_groups(model: TinyLM, weight_decay: float) -> list[dict[str, Any]]:
    """Weight decay for matrices only. Biases and layer-norm gains are vectors; shrinking
    them toward zero does not regularise anything and hurts the norms."""
    matrices = [p for p in model.parameters() if p.dim() >= 2]
    vectors = [p for p in model.parameters() if p.dim() < 2]
    return [
        {"params": matrices, "weight_decay": weight_decay},
        {"params": vectors, "weight_decay": 0.0},
    ]


def as_tensor(tokens: array[int] | Tensor) -> Tensor:
    if isinstance(tokens, Tensor):
        return tokens.long()
    return torch.tensor(tokens, dtype=torch.long)


def batch(
    tokens: Tensor, context: int, size: int, generator: torch.Generator
) -> tuple[Tensor, Tensor]:
    """``size`` random windows of ``context`` tokens and, as targets, the same windows
    moved one token to the right."""
    if len(tokens) < context + 1:
        need = context + 1
        raise TrainError(
            f"{len(tokens)} tokens are too few for a context of {context}: need {need}"
        )
    starts = torch.randint(0, len(tokens) - context, (size,), generator=generator)
    offsets = torch.arange(context)
    windows = starts[:, None] + offsets[None, :]
    return tokens[windows], tokens[windows + 1]


@torch.no_grad()
def evaluate(model: TinyLM, tokens: Tensor, config: TrainConfig) -> float:
    """Mean loss over ``eval_batches`` batches. The batches are drawn from a generator
    seeded the same way every time, so two evaluations are of the same text and their
    difference is the model's, not the sample's."""
    was_training = model.training
    model.eval()
    generator = torch.Generator().manual_seed(config.seed + 1)
    total = 0.0
    for _ in range(config.eval_batches):
        x, y = batch(tokens, model.config.context, config.batch_size, generator)
        total += model.loss(x, y).item()
    model.train(was_training)
    return total / config.eval_batches


def save_checkpoint(
    path: Path,
    model: TinyLM,
    optimizer: torch.optim.Optimizer,
    generator: torch.Generator,
    step: int,
    config: TrainConfig,
    log: list[LogRow],
    pending: tuple[float, int],
) -> None:
    """Write to a temporary file and rename, so a run killed mid-write leaves the
    previous checkpoint intact instead of half a file."""
    state = {
        "model_config": asdict(model.config),
        "train_config": asdict(config),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "sampler": generator.get_state(),
        "torch_rng": torch.get_rng_state(),  # dropout draws from the global generator
        "step": step,
        "log": [asdict(row) for row in log],
        "pending_loss": pending[0],
        "pending_steps": pending[1],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def load_checkpoint(path: Path) -> dict[str, Any]:
    try:
        # weights_only refuses anything but tensors and plain containers, so a
        # checkpoint from somewhere else cannot run code when it is opened.
        state: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=True)
    except FileNotFoundError:
        raise TrainError(f"no checkpoint at {path}") from None
    return state


def load_model(path: Path) -> TinyLM:
    """The model from a checkpoint, in evaluation mode."""
    state = load_checkpoint(path)
    model = TinyLM(ModelConfig(**state["model_config"]))
    model.load_state_dict(state["model"])
    return model.eval()


def fit(
    model_config: ModelConfig,
    train_tokens: array[int] | Tensor,
    validation_tokens: array[int] | Tensor,
    config: TrainConfig,
    out: Path,
    *,
    resume: bool = False,
    stop_after: int | None = None,
) -> tuple[TinyLM, list[LogRow]]:
    """Train and return the model and its log.

    A checkpoint is written to ``out`` at every evaluation and at the end, and copied to
    ``best.pt`` whenever the validation loss is the lowest so far. With
    ``resume`` the run continues from the checkpoint in ``out``, which must have been
    made with the same model and training settings. ``stop_after`` ends the call early
    after that many optimizer steps in total, as an interruption would.
    """
    train_data, validation_data = as_tensor(train_tokens), as_tensor(validation_tokens)
    for name, data in (("training", train_data), ("validation", validation_data)):
        if len(data) < model_config.context + 1:  # before any memory is spent on the model
            raise TrainError(
                f"{len(data)} {name} tokens are too few for a context of {model_config.context}"
            )
    path = out / CHECKPOINT
    torch.manual_seed(config.seed)
    model = TinyLM(model_config)
    optimizer = torch.optim.AdamW(
        parameter_groups(model, config.weight_decay), lr=config.learning_rate, betas=(0.9, 0.95)
    )
    generator = torch.Generator().manual_seed(config.seed)
    step, log, seconds_before = 0, [], 0.0
    running, counted = 0.0, 0

    if resume:
        state = load_checkpoint(path)
        if state["model_config"] != asdict(model_config):
            raise TrainError("the checkpoint was made with a different model configuration")
        if state["train_config"] != asdict(config):
            raise TrainError("the checkpoint was made with different training settings")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        generator.set_state(state["sampler"])
        torch.set_rng_state(state["torch_rng"])
        step = state["step"]
        log = [LogRow(**row) for row in state["log"]]
        running, counted = state["pending_loss"], state["pending_steps"]
        seconds_before = log[-1].seconds if log else 0.0
    elif path.exists():
        raise TrainError(
            f"{path} already exists; pass resume=True to continue it or choose another folder"
        )

    model.train()
    started = time.perf_counter()
    last = config.steps if stop_after is None else min(config.steps, stop_after)
    while step < last:
        rate = learning_rate(step, config)
        for group in optimizer.param_groups:
            group["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(config.accumulate):
            x, y = batch(train_data, model_config.context, config.batch_size, generator)
            # Dividing keeps the summed gradient equal to the gradient of the mean loss
            # over all accumulated batches, as if they had been one large batch.
            loss = model.loss(x, y) / config.accumulate
            loss.backward()  # type: ignore[no-untyped-call]
            step_loss += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()
        step += 1
        running += step_loss
        counted += 1

        if step % config.eval_every == 0 or step == config.steps:
            seconds = seconds_before + time.perf_counter() - started
            row = LogRow(
                step, rate, running / counted, evaluate(model, validation_data, config), seconds
            )
            improved = all(row.validation_loss < earlier.validation_loss for earlier in log)
            log.append(row)
            running, counted = 0.0, 0
            save_checkpoint(path, model, optimizer, generator, step, config, log, (0.0, 0))
            if improved:
                # The run goes on to the last step, and may train past its best. Keep the
                # model as it was at the lowest validation loss so far next to the latest.
                shutil.copyfile(path, out / BEST)

    if step < config.steps and counted:
        # Interrupted between evaluations: keep what is needed to carry on exactly.
        save_checkpoint(path, model, optimizer, generator, step, config, log, (running, counted))
    return model, log
