import json
import math
from pathlib import Path

import pytest

from tiny_llm.cli import main
from tiny_llm.compare import CompareError, format_table, summaries, summarise

DATA = {
    "source": "corpus.txt",
    "vocab_size": 64,
    "train_tokens": 9000,
    "validation_tokens": 500,
    "train_characters": 18000,
    "validation_characters": 1000,
}


def write_run(
    root: Path,
    name: str,
    losses: list[tuple[float, float]],
    *,
    layers: int = 2,
    width: int = 32,
    dropout: float = 0.0,
    parameters: int = 1000,
    data: dict[str, object] | None = None,
) -> Path:
    """A run folder whose log has one evaluation every 100 steps with ``losses`` as
    (training, validation) pairs."""
    run = root / name
    run.mkdir(parents=True)
    record = {
        "model": {"layers": layers, "heads": 2, "width": width, "dropout": dropout},
        "parameters": parameters,
        "data": DATA if data is None else data,
        "log": [
            {"step": 100 * (i + 1), "train_loss": t, "validation_loss": v}
            for i, (t, v) in enumerate(losses)
        ],
    }
    (run / "log.json").write_text(json.dumps(record))
    return run


def test_a_run_is_reduced_to_its_best_evaluation_and_its_final_gap(tmp_path: Path) -> None:
    run = write_run(tmp_path, "a", [(4.0, 4.1), (3.0, 3.4), (2.5, 3.5), (2.0, 3.7)])
    summary, data = summarise(run)
    assert (summary.name, summary.layers, summary.width, summary.steps) == ("a", 2, 32, 400)
    assert (summary.best_validation, summary.best_step) == (3.4, 200)
    assert summary.past_its_best
    assert (summary.final_training, summary.final_validation) == (2.0, 3.7)
    assert summary.gap == pytest.approx(1.7)
    # 3.4 nats per token, two characters per token.
    assert summary.bits_per_character == pytest.approx(3.4 / math.log(2) / 2)
    assert data == DATA


def test_a_run_still_improving_is_not_past_its_best_and_ties_go_to_the_earlier_step(
    tmp_path: Path,
) -> None:
    improving, _ = summarise(write_run(tmp_path, "a", [(4.0, 4.1), (3.0, 3.4)]))
    assert improving.best_step == 200 and not improving.past_its_best
    tied, _ = summarise(write_run(tmp_path, "b", [(4.0, 3.4), (3.0, 3.4)]))
    assert tied.best_step == 100


def test_runs_are_ordered_by_size_and_the_best_is_marked(tmp_path: Path) -> None:
    big = write_run(tmp_path, "big", [(3.0, 3.6)], layers=6, width=64, parameters=9000)
    small = write_run(tmp_path, "small", [(3.9, 3.9)], parameters=500)
    dropped = write_run(tmp_path, "mid-dropout", [(3.3, 3.5)], dropout=0.1, parameters=2000)
    mid = write_run(tmp_path, "mid", [(3.0, 3.55)], parameters=2000)
    rows = summaries([big, small, dropped, mid])
    assert [r.name for r in rows] == ["small", "mid", "mid-dropout", "big"]
    lines = format_table(rows).splitlines()
    assert len(lines) == 6
    assert lines[4] == (
        "| mid-dropout (best) | 2 x 32 | 0.1 | 2,000 | 3.500 | 100 of 100 | 2.52 | 3.300 | +0.200 |"
    )
    assert sum("(best)" in line for line in lines) == 1
    assert "(best)" not in format_table(rows[:1])


def test_runs_on_different_data_are_not_put_in_one_table(tmp_path: Path) -> None:
    a = write_run(tmp_path, "a", [(3.0, 3.5)])
    b = write_run(tmp_path, "b", [(3.0, 3.5)], data={**DATA, "vocab_size": 128})
    with pytest.raises(CompareError, match=r"b and a were trained on different data \(vocab_size"):
        summaries([a, b])
    with pytest.raises(CompareError, match="at least one"):
        summaries([])


def test_folders_that_are_not_runs_are_refused(tmp_path: Path) -> None:
    with pytest.raises(CompareError, match=r"no log\.json"):
        summarise(tmp_path)
    (tmp_path / "log.json").write_text("{}")
    with pytest.raises(CompareError, match="not a training log"):
        summarise(tmp_path)
    empty = write_run(tmp_path, "empty", [])
    with pytest.raises(CompareError, match="no evaluations"):
        summarise(empty)


def test_the_command_prints_the_table(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a = write_run(tmp_path, "a", [(3.0, 3.5)])
    b = write_run(tmp_path, "b", [(3.0, 3.4)], parameters=2000)
    assert main(["compare", str(a), str(b)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("| Run | Layers x width |") and out[3].startswith("| b (best) |")
    assert main(["compare", str(tmp_path / "missing")]) == 1
    assert "tiny-llm: no log.json in" in capsys.readouterr().out


def test_a_log_written_by_train_can_be_compared(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.txt"
    text = "".join(
        f"the quick brown fox jumps over the lazy dog number {i % 7}\n" for i in range(400)
    )
    corpus.write_text(text, encoding="utf-8")
    tokens = str(tmp_path / "tokens")
    assert main(["prepare", str(corpus), "--out", tokens, "--vocab-size", "300"]) == 0
    small = ["--layers", "1", "--heads", "2", "--context", "16", "--batch-size", "8"]
    short = ["--steps", "20", "--warmup-steps", "2", "--eval-every", "10", "--eval-batches", "2"]
    for name, width in (("narrow", "16"), ("wide", "32")):
        out = str(tmp_path / name)
        assert (
            main(["train", "--data", tokens, "--out", out, "--width", width, *small, *short]) == 0
        )
    rows = summaries([tmp_path / "wide", tmp_path / "narrow"])
    assert [r.name for r in rows] == ["narrow", "wide"]
    assert all(r.steps == 20 and r.best_step in (10, 20) for r in rows)
    assert rows[0].parameters < rows[1].parameters
