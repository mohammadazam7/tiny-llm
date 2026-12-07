import json
from pathlib import Path

import pytest

from tiny_llm.cli import main

TEXT = "".join(f"the quick brown fox jumps over the lazy dog number {i % 7}\n" for i in range(400))
SMALL = ["--layers", "1", "--heads", "2", "--width", "16", "--context", "16"]
SHORT = ["--steps", "20", "--warmup-steps", "2", "--eval-every", "10", "--eval-batches", "2"]


@pytest.fixture
def data(tmp_path: Path) -> Path:
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(TEXT, encoding="utf-8")
    assert (
        main(["prepare", str(corpus), "--out", str(tmp_path / "tokens"), "--vocab-size", "300"])
        == 0
    )
    return tmp_path / "tokens"


def train(data: Path, out: Path, *extra: str) -> int:
    return main(["train", "--data", str(data), "--out", str(out), *SMALL, *SHORT, *extra])


def test_train_writes_a_run_folder_that_sample_can_use_alone(
    data: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = tmp_path / "run"
    assert train(data, run) == 0
    out = capsys.readouterr().out
    assert "parameters, 20 steps" in out
    assert "step     10  train " in out and "step     20  train " in out
    assert sorted(p.name for p in run.iterdir()) == [
        "best.pt",
        "checkpoint.pt",
        "log.json",
        "tokenizer.json",
    ]

    record = json.loads((run / "log.json").read_text())
    vocab = record["model"]["vocab_size"]
    assert 256 < vocab <= 300 and record["model"]["width"] == 16
    assert record["parameters"] == vocab * 16 + 16 * 16 + (12 * 16 * 16 + 13 * 16) + 2 * 16
    assert [row["step"] for row in record["log"]] == [10, 20]
    assert record["data"]["source"] == "corpus.txt" and record["threads"] >= 1

    assert main(["sample", "--run", str(run), "--prompt", "the quick", "--tokens", "12"]) == 0
    text = capsys.readouterr().out
    assert text.startswith("the quick") and len(text) > len("the quick\n")


def test_sampling_with_the_same_seed_prints_the_same_text(
    data: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = tmp_path / "run"
    train(data, run)
    capsys.readouterr()
    command = ["sample", "--run", str(run), "--prompt", "fox", "--tokens", "20", "--top-k", "20"]
    main([*command, "--seed", "3"])
    first = capsys.readouterr().out
    main([*command, "--seed", "3"])
    assert capsys.readouterr().out == first


def test_a_run_is_resumed_only_when_asked(
    data: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = tmp_path / "run"
    assert train(data, run) == 0
    assert train(data, run) == 1
    assert "already exists" in capsys.readouterr().out
    assert train(data, run, "--resume") == 0  # already finished: nothing more to do


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--width", "30", "--heads", "4"], "not divisible by heads"),
        (["--steps", "2"], "warmup_steps"),
        (["--context", "5000"], "training tokens are too few for a context of 5000"),
    ],
)
def test_bad_settings_are_reported_in_one_line(
    data: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], extra: list[str], message: str
) -> None:
    assert train(data, tmp_path / "run", *extra) == 1
    out = capsys.readouterr().out.strip().splitlines()
    assert out[-1].startswith("tiny-llm: ") and message in out[-1]


def test_missing_data_and_missing_runs_are_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["train", "--data", str(tmp_path / "none"), "--out", str(tmp_path / "run")]) == 1
    assert "tiny-llm: " in capsys.readouterr().out
    assert main(["sample", "--run", str(tmp_path / "none")]) == 1
    assert "no checkpoint" in capsys.readouterr().out


def test_sample_stats_go_to_stderr_and_leave_stdout_as_the_sample(
    data: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = tmp_path / "run"
    train(data, run)
    capsys.readouterr()
    command = ["sample", "--run", str(run), "--prompt", "the quick brown", "--tokens", "30"]
    assert main([*command, "--stats"]) == 0
    captured = capsys.readouterr()
    assert captured.out.startswith("the quick brown")
    assert "distinct-3" in captured.err and "repeat an earlier one" in captured.err
