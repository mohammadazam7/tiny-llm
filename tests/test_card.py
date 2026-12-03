import json
import math
from pathlib import Path

import pytest

from tiny_llm.card import render
from tiny_llm.cli import main
from tiny_llm.compare import CompareError

RESULTS = Path(__file__).parent.parent / "docs" / "results"


def run_from(name: str, tmp_path: Path) -> Path:
    """A run folder holding one of the committed logs."""
    run = tmp_path / name
    run.mkdir()
    (run / "log.json").write_text((RESULTS / f"{name}.json").read_text())
    return run


def test_the_card_of_the_base_run_states_what_its_log_says(tmp_path: Path) -> None:
    text = render(run_from("base-4x128", tmp_path))
    lines = text.splitlines()
    assert lines[0] == "# Model card: base-4x128"
    assert "940,800 parameters, trained from scratch on tinyshakespeare.txt." in lines[2]
    assert "- 4 layers, 4 heads, width 128, context 128 tokens, dropout 0." in lines
    assert any("SHA-256 `86c4e6aa9db7c042" in line for line in lines)
    assert any(
        line.startswith("- 409,109 training tokens (1,003,856 characters)") for line in lines
    )
    assert "- 3,000 steps of AdamW, 32 sequences per step, seed 0." in lines
    result = next(line for line in lines if line.startswith("- Best validation loss"))
    assert "3.446 nats per token at step 2,250 of 3,000" in result
    assert f"perplexity {math.exp(3.446):.1f}" in result and "2.18 bits per character" in result


def test_the_limits_are_read_from_the_log_not_written_once(tmp_path: Path) -> None:
    large = render(run_from("large-6x192", tmp_path))
    assert "The saved model is past its best." in large and "is 0.549 higher at the end" in large
    assert "7.1 parameters per training token. With more parameters than tokens" in large

    small = render(run_from("small-2x64", tmp_path))
    assert "Validation loss was still falling at the last step" in small
    assert "past its best" not in small
    assert "0.4 parameters per training token. The corpus is larger than the model." in small


def test_accumulated_batches_are_counted_in_the_step_size(tmp_path: Path) -> None:
    run = run_from("base-4x128", tmp_path)
    record = json.loads((run / "log.json").read_text())
    record["training"]["accumulate"] = 4
    (run / "log.json").write_text(json.dumps(record))
    assert "128 sequences per step" in render(run)


def test_a_log_missing_what_the_card_needs_is_refused(tmp_path: Path) -> None:
    run = run_from("base-4x128", tmp_path)
    record = json.loads((run / "log.json").read_text())
    del record["training"]
    (run / "log.json").write_text(json.dumps(record))
    with pytest.raises(CompareError, match="not a training log"):
        render(run)
    with pytest.raises(CompareError, match=r"no log\.json"):
        render(tmp_path / "nothing")


def test_the_command_prints_or_writes_the_card(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = run_from("base-4x128-dropout-0.1", tmp_path)
    assert main(["card", str(run)]) == 0
    assert capsys.readouterr().out == render(run)
    out = tmp_path / "cards" / "card.md"
    assert main(["card", str(run), "--out", str(out)]) == 0
    assert out.read_text() == render(run)
    assert main(["card", str(tmp_path / "missing")]) == 1


def test_the_card_says_whether_the_best_model_was_kept(tmp_path: Path) -> None:
    run = run_from("large-6x192", tmp_path)
    without = render(run)
    assert "was trained before `best.pt` was kept" in without
    assert "the model at step 1,250 was not saved" in without
    (run / "best.pt").write_bytes(b"")
    kept = render(run)
    assert "also holds `best.pt`, the model as it was at step 1,250" in kept
    assert "tiny-llm sample --best" in kept and "was not saved" not in kept
    # A run that never passed its best says nothing about either.
    still = run_from("small-2x64", tmp_path)
    (still / "best.pt").write_bytes(b"")
    assert "best.pt" not in render(still)
