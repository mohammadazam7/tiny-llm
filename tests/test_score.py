import math
from pathlib import Path

import pytest
import torch

from tiny_llm.cli import main
from tiny_llm.model import ModelConfig, TinyLM
from tiny_llm.score import ScoreError, format_score, score
from tiny_llm.tokenizer import Tokenizer

TEXT = "the cat sat on the mat and the dog sat on the log. " * 20


@pytest.fixture(scope="module")
def pieces() -> tuple[TinyLM, Tokenizer]:
    torch.manual_seed(0)
    tokenizer = Tokenizer.train(TEXT, 280)
    config = ModelConfig(vocab_size=tokenizer.vocab_size, context=8, layers=1, heads=2, width=16)
    return TinyLM(config), tokenizer


def test_every_token_but_the_first_of_each_window_is_predicted_once(
    pieces: tuple[TinyLM, Tokenizer],
) -> None:
    model, tokenizer = pieces
    ids = tokenizer.encode(TEXT)
    result = score(model, tokenizer, TEXT)
    windows = math.ceil((len(ids) - 1) / model.config.context)
    assert result.tokens == len(ids) and result.predicted == len(ids) - 1
    assert windows > 3  # the text really spans several windows
    assert result.characters == len(TEXT)


def test_the_score_is_the_models_own_loss_on_one_window(pieces: tuple[TinyLM, Tokenizer]) -> None:
    model, tokenizer = pieces
    short = tokenizer.decode(tokenizer.encode(TEXT)[:9])  # exactly one full window
    ids = torch.tensor(tokenizer.encode(short))
    assert len(ids) == 9
    with torch.no_grad():
        expected = float(model.loss(ids[:-1].unsqueeze(0), ids[1:].unsqueeze(0)))
    result = score(model, tokenizer, short)
    assert result.nats_per_token == pytest.approx(expected, rel=1e-5)
    assert result.perplexity == pytest.approx(math.exp(expected), rel=1e-5)
    assert result.bits_per_character == pytest.approx(
        expected * 8 / math.log(2) / len(short), rel=1e-5
    )


def test_a_trained_model_scores_its_own_text_better_than_an_untrained_one(
    pieces: tuple[TinyLM, Tokenizer],
) -> None:
    model, tokenizer = pieces
    before = score(model, tokenizer, TEXT).nats_per_token
    ids = torch.tensor(tokenizer.encode(TEXT))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    for step in range(150):
        start = (step * 7) % (len(ids) - 9)
        x, y = ids[start : start + 8].unsqueeze(0), ids[start + 1 : start + 9].unsqueeze(0)
        optimizer.zero_grad()
        model.loss(x, y).backward()
        optimizer.step()
    assert score(model, tokenizer, TEXT).nats_per_token < before / 2


def test_texts_that_cannot_be_scored_are_refused(pieces: tuple[TinyLM, Tokenizer]) -> None:
    model, tokenizer = pieces
    with pytest.raises(ScoreError, match="at least two tokens"):
        score(model, tokenizer, "")
    other = Tokenizer.train(TEXT + " zebra quantum xylophone " * 30, 400)
    with pytest.raises(ScoreError, match="does not belong"):
        score(model, other, " zebra quantum xylophone " * 5)
    assert format_score("a.txt", score(model, tokenizer, TEXT)).startswith(
        "a.txt: 1,020 characters"
    )


def test_the_command_scores_each_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("".join(f"the quick brown fox number {i % 7}\n" for i in range(300)))
    tokens = str(tmp_path / "tokens")
    assert main(["prepare", str(corpus), "--out", tokens, "--vocab-size", "300"]) == 0
    run = tmp_path / "run"
    small = [
        "--layers",
        "1",
        "--heads",
        "2",
        "--width",
        "16",
        "--context",
        "16",
        "--batch-size",
        "8",
    ]
    short = ["--steps", "20", "--warmup-steps", "2", "--eval-every", "10", "--eval-batches", "2"]
    assert main(["train", "--data", tokens, "--out", str(run), *small, *short]) == 0
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("the quick brown fox number 3\n" * 10)
    b.write_text("an entirely different sentence about tea\n" * 10)
    capsys.readouterr()
    assert main(["score", str(run), str(a), str(b)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split(":")[0] for line in lines] == ["a.txt", "b.txt"]
    assert main(["score", str(run), str(a), "--best"]) == 0
    assert main(["score", str(run), str(tmp_path / "missing.txt")]) == 1
