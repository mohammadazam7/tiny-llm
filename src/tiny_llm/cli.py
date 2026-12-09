"""``tiny-llm``: prepare data, train a model and sample from it."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import torch

from tiny_llm.card import render as render_card
from tiny_llm.chart import Curve, loss_chart
from tiny_llm.compare import LOG as RUN_LOG
from tiny_llm.compare import CompareError, curve, format_table, summaries
from tiny_llm.data import META, DataError, prepare, read_tokens
from tiny_llm.diversity import diversity, format_diversity
from tiny_llm.model import ConfigError, ModelConfig
from tiny_llm.sample import generate
from tiny_llm.score import ScoreError, format_score
from tiny_llm.score import score as score_text
from tiny_llm.tokenizer import Tokenizer
from tiny_llm.train import BEST, CHECKPOINT, TrainConfig, TrainError, fit, load_model

LOG = RUN_LOG


def _prepare(args: argparse.Namespace) -> int:
    result = prepare(args.corpus, args.out, args.vocab_size, args.validation_share)
    print(
        f"vocabulary {result.vocab_size}, {result.train_tokens} training and "
        f"{result.validation_tokens} validation tokens, "
        f"{result.characters_per_token:.2f} characters per token, written to {args.out}"
    )
    return 0


def _train(args: argparse.Namespace) -> int:
    meta = json.loads((args.data / META).read_text(encoding="utf-8"))
    model_config = ModelConfig(
        vocab_size=meta["vocab_size"],
        context=args.context,
        layers=args.layers,
        heads=args.heads,
        width=args.width,
        dropout=args.dropout,
    )
    config = TrainConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        accumulate=args.accumulate,
        eval_every=args.eval_every,
        eval_batches=args.eval_batches,
        seed=args.seed,
    )
    print(f"{model_config.parameter_count():,} parameters, {config.steps} steps")
    _, log = fit(
        model_config,
        read_tokens(args.data / "train.bin"),
        read_tokens(args.data / "validation.bin"),
        config,
        args.out,
        resume=args.resume,
    )
    for row in log:
        print(
            f"step {row.step:>6}  train {row.train_loss:.3f}  "
            f"validation {row.validation_loss:.3f}  {row.seconds:8.1f} s"
        )
    # The tokenizer travels with the run, so sampling needs nothing but this folder.
    tokenizer = (args.data / "tokenizer.json").read_text(encoding="utf-8")
    (args.out / "tokenizer.json").write_text(tokenizer, encoding="utf-8")
    record = {
        "model": asdict(model_config),
        "training": asdict(config),
        "parameters": model_config.parameter_count(),
        "data": meta,
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "log": [asdict(row) for row in log],
    }
    (args.out / LOG).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return 0


def _sample(args: argparse.Namespace) -> int:
    checkpoint = args.run / (BEST if args.best else CHECKPOINT)
    if args.best and not checkpoint.is_file():
        raise TrainError(f"no {BEST} in {args.run}; the run was trained before it was kept")
    model = load_model(checkpoint)
    tokenizer = Tokenizer.load(args.run / "tokenizer.json")
    prompt = tokenizer.encode(args.prompt)
    if not prompt:
        raise DataError("the prompt is empty")
    out = generate(
        model,
        prompt,
        args.tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        generator=torch.Generator().manual_seed(args.seed),
    )
    text = tokenizer.decode(out)
    print(text)
    if args.stats:
        # On stderr, so the sample on stdout can still be piped on its own.
        print(format_diversity(diversity(text)), file=sys.stderr)
    return 0


def _compare(args: argparse.Namespace) -> int:
    rows = summaries(args.runs)
    print(format_table(rows))
    if args.chart is not None:
        by_name = {run.name: run for run in args.runs}
        curves = [Curve(*curve(by_name[row.name])) for row in rows]
        args.chart.parent.mkdir(parents=True, exist_ok=True)
        args.chart.write_text(loss_chart(curves), encoding="utf-8")
        print(f"chart written to {args.chart}")
    return 0


def _score(args: argparse.Namespace) -> int:
    checkpoint = args.run / (BEST if args.best else CHECKPOINT)
    if args.best and not checkpoint.is_file():
        raise TrainError(f"no {BEST} in {args.run}; the run was trained before it was kept")
    model = load_model(checkpoint)
    tokenizer = Tokenizer.load(args.run / "tokenizer.json")
    for path in args.texts:
        print(format_score(path.name, score_text(model, tokenizer, path.read_text("utf-8"))))
    return 0


def _card(args: argparse.Namespace) -> int:
    text = render_card(args.run)
    if args.out is None:
        print(text, end="")
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"model card written to {args.out}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tiny-llm")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="train a tokenizer and write token shards")
    p.add_argument("corpus", type=Path, help="a UTF-8 text file")
    p.add_argument("--out", type=Path, default=Path("data/tokens"))
    p.add_argument("--vocab-size", type=int, default=512)
    p.add_argument("--validation-share", type=float, default=0.1)
    p.set_defaults(run_command=_prepare)

    t = sub.add_parser("train", help="train a model on prepared token shards")
    t.add_argument("--data", type=Path, default=Path("data/tokens"))
    t.add_argument("--out", type=Path, required=True, help="folder for the checkpoint and log")
    t.add_argument("--layers", type=int, default=4)
    t.add_argument("--heads", type=int, default=4)
    t.add_argument("--width", type=int, default=128)
    t.add_argument("--context", type=int, default=128)
    t.add_argument("--dropout", type=float, default=0.0)
    t.add_argument("--steps", type=int, default=2000)
    t.add_argument("--batch-size", type=int, default=32)
    t.add_argument("--learning-rate", type=float, default=1e-3)
    t.add_argument("--warmup-steps", type=int, default=100)
    t.add_argument("--weight-decay", type=float, default=0.1)
    t.add_argument("--accumulate", type=int, default=1)
    t.add_argument("--eval-every", type=int, default=200)
    t.add_argument("--eval-batches", type=int, default=20)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--resume", action="store_true", help="continue the run in --out")
    t.set_defaults(run_command=_train)

    s = sub.add_parser("sample", help="generate text from a trained run")
    s.add_argument("--run", type=Path, required=True, help="a folder written by train")
    s.add_argument("--prompt", default="\n")
    s.add_argument("--tokens", type=int, default=200)
    s.add_argument("--temperature", type=float, default=0.8)
    s.add_argument("--top-k", type=int, default=None)
    s.add_argument("--top-p", type=float, default=None)
    s.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.0,
        help="push down tokens seen in the last 64; 1.0 is off, 1.1 to 1.3 is mild",
    )
    s.add_argument("--seed", type=int, default=0)
    s.add_argument(
        "--best",
        action="store_true",
        help="sample from the model at its lowest validation loss, not the last step",
    )
    s.add_argument(
        "--stats",
        action="store_true",
        help="also print how repetitive the sample is (distinct-3 and repeated 3-word "
        "sequences) on standard error",
    )
    s.set_defaults(run_command=_sample)

    c = sub.add_parser("compare", help="put the logs of several runs side by side")
    c.add_argument("runs", type=Path, nargs="+", help="folders written by train")
    c.add_argument("--chart", type=Path, help="also write the validation curves as an SVG")
    c.set_defaults(run_command=_compare)

    sc = sub.add_parser("score", help="how well a model predicts each of some texts")
    sc.add_argument("run", type=Path, help="a folder written by train")
    sc.add_argument("texts", type=Path, nargs="+", help="UTF-8 text files to score")
    sc.add_argument("--best", action="store_true", help="score with best.pt, not the last step")
    sc.set_defaults(run_command=_score)

    k = sub.add_parser("card", help="write the model card of a run from its log")
    k.add_argument("run", type=Path, help="a folder written by train")
    k.add_argument("--out", type=Path, help="write the Markdown here instead of printing it")
    k.set_defaults(run_command=_card)

    args = parser.parse_args(argv)
    try:
        code: int = args.run_command(args)
    except (
        CompareError,
        ScoreError,
        DataError,
        ConfigError,
        TrainError,
        OSError,
        UnicodeDecodeError,
        ValueError,
    ) as err:
        print(f"tiny-llm: {err}")
        return 1
    return code


if __name__ == "__main__":
    raise SystemExit(main())
