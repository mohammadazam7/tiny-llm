import pytest

from tiny_llm.diversity import diversity, format_diversity


def test_a_loop_repeats_and_fresh_text_does_not() -> None:
    loop = diversity("to be or " * 10, n=3)
    assert loop.words == 30 and loop.distinct == pytest.approx(3 / 28)
    assert loop.repeated == pytest.approx(25 / 28)
    fresh = diversity("one two three four five six", n=2)
    assert (fresh.distinct, fresh.repeated) == (1.0, 0.0)


def test_short_text_and_bad_n_are_refused() -> None:
    with pytest.raises(ValueError, match="fewer than 3 words"):
        diversity("two words")
    with pytest.raises(ValueError, match="at least 1"):
        diversity("a b c", n=0)


def test_the_summary_line() -> None:
    line = format_diversity(diversity("a b a b", n=2))
    assert line == "4 words, distinct-2 0.67, 33% of 2-word sequences repeat an earlier one"


def test_the_module_measures_files(tmp_path, capsys) -> None:  # type: ignore[no-untyped-def]
    from tiny_llm.diversity import main

    loop = tmp_path / "loop.txt"
    loop.write_text("to be or " * 10)
    short = tmp_path / "short.txt"
    short.write_text("two words")
    assert main([str(loop), str(short)]) == 2
    out = capsys.readouterr().out.splitlines()
    assert out[0].endswith(
        "30 words, distinct-3 0.11, 89% of 3-word sequences repeat an earlier one"
    )
    assert out[1].endswith("the text has fewer than 3 words")
    assert main([str(loop), "-n", "1"]) == 0
