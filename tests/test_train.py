import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from tiny_llm.model import ModelConfig
from tiny_llm.train import (
    CHECKPOINT,
    TrainConfig,
    TrainError,
    batch,
    evaluate,
    fit,
    learning_rate,
    load_checkpoint,
    load_model,
    parameter_groups,
)

MODEL = ModelConfig(vocab_size=40, context=16, layers=2, heads=2, width=32)
FAST = TrainConfig(steps=40, batch_size=8, warmup_steps=5, eval_every=10, eval_batches=3)


def repeating(length: int = 4000) -> torch.Tensor:
    """A sequence with structure to learn: 0, 1, ..., 39, 0, 1, ..."""
    return torch.arange(length) % MODEL.vocab_size


def test_the_rate_warms_up_in_a_line_then_follows_a_cosine_to_the_floor() -> None:
    config = TrainConfig(steps=1000, learning_rate=1e-3, warmup_steps=100, final_lr_share=0.1)
    assert learning_rate(0, config) == pytest.approx(1e-5)
    assert learning_rate(49, config) == pytest.approx(5e-4)
    assert learning_rate(99, config) == pytest.approx(1e-3)
    assert learning_rate(100, config) == pytest.approx(1e-3)  # the peak, right after warmup
    halfway = 100 + (999 - 100) / 2
    assert learning_rate(round(halfway), config) == pytest.approx(5.5e-4, rel=1e-2)
    assert learning_rate(999, config) == pytest.approx(1e-4)
    rates = [learning_rate(s, config) for s in range(1000)]
    assert rates[:100] == sorted(rates[:100]) and rates[100:] == sorted(rates[100:], reverse=True)


def test_without_warmup_the_first_step_is_already_at_the_peak() -> None:
    config = TrainConfig(steps=10, learning_rate=2e-3, warmup_steps=0, final_lr_share=0.0)
    assert learning_rate(0, config) == pytest.approx(2e-3)
    assert learning_rate(9, config) == pytest.approx(0.0, abs=1e-12)


def test_only_matrices_are_decayed() -> None:
    from tiny_llm.model import TinyLM

    model = TinyLM(MODEL)
    decayed, plain = parameter_groups(model, 0.1)
    assert decayed["weight_decay"] == 0.1 and plain["weight_decay"] == 0.0
    assert all(p.dim() >= 2 for p in decayed["params"])
    assert all(p.dim() == 1 for p in plain["params"])
    counted = sum(p.numel() for g in (decayed, plain) for p in g["params"])
    assert counted == model.parameter_count()  # every parameter is in exactly one group


def test_targets_are_the_inputs_moved_one_token_to_the_right() -> None:
    tokens = torch.arange(100)
    x, y = batch(tokens, 16, 5, torch.Generator().manual_seed(0))
    assert x.shape == y.shape == (5, 16)
    assert torch.equal(y, x + 1)
    assert int(y.max()) <= 99
    with pytest.raises(TrainError, match="16 tokens are too few for a context of 16: need 17"):
        batch(torch.arange(16), 16, 1, torch.Generator())


def test_the_last_window_of_the_data_can_be_drawn() -> None:
    tokens = torch.arange(18)  # starts 0 and 1 are both valid for a context of 16
    generator = torch.Generator().manual_seed(0)
    starts = {int(batch(tokens, 16, 1, generator)[0][0, 0]) for _ in range(50)}
    assert starts == {0, 1}


def test_training_learns_a_pattern_and_logs_every_evaluation(tmp_path: Path) -> None:
    config = replace(FAST, learning_rate=1e-2)
    model, log = fit(MODEL, repeating(), repeating(600), config, tmp_path)
    assert [row.step for row in log] == [10, 20, 30, 40]
    assert log[0].validation_loss < math.log(MODEL.vocab_size)
    assert log[-1].validation_loss < 0.5 < log[0].validation_loss
    assert log[-1].train_loss < log[0].train_loss
    assert log[-1].learning_rate == pytest.approx(learning_rate(39, config))
    assert log[-1].seconds >= log[0].seconds > 0
    assert model.training


def test_evaluation_is_the_same_text_every_time(tmp_path: Path) -> None:
    model, _ = fit(MODEL, repeating(), repeating(600), replace(FAST, steps=10), tmp_path)
    data = repeating(600)
    assert evaluate(model, data, FAST) == evaluate(model, data, FAST)
    assert model.training  # evaluation puts the model back the way it found it


def test_a_resumed_run_ends_with_the_same_weights_as_an_uninterrupted_one(tmp_path: Path) -> None:
    config = replace(FAST, accumulate=2)
    straight, straight_log = fit(MODEL, repeating(), repeating(600), config, tmp_path / "a")
    # Stopped at step 17, between two evaluations, then resumed.
    fit(MODEL, repeating(), repeating(600), config, tmp_path / "b", stop_after=17)
    assert load_checkpoint(tmp_path / "b" / CHECKPOINT)["step"] == 17
    resumed, resumed_log = fit(
        MODEL, repeating(), repeating(600), config, tmp_path / "b", resume=True
    )
    for (name, a), (_, b) in zip(
        straight.state_dict().items(), resumed.state_dict().items(), strict=True
    ):
        assert torch.equal(a, b), name
    assert [(r.step, r.train_loss, r.validation_loss) for r in resumed_log] == [
        (r.step, r.train_loss, r.validation_loss) for r in straight_log
    ]


def test_resuming_with_dropout_is_exact_too(tmp_path: Path) -> None:
    noisy = replace(MODEL, dropout=0.2)
    config = replace(FAST, steps=20)
    straight, _ = fit(noisy, repeating(), repeating(600), config, tmp_path / "a")
    fit(noisy, repeating(), repeating(600), config, tmp_path / "b", stop_after=10)
    resumed, _ = fit(noisy, repeating(), repeating(600), config, tmp_path / "b", resume=True)
    assert all(
        torch.equal(a, b)
        for a, b in zip(straight.state_dict().values(), resumed.state_dict().values(), strict=True)
    )


def test_accumulating_two_batches_is_one_step_on_their_mean_gradient(tmp_path: Path) -> None:
    one, log_one = fit(MODEL, repeating(), repeating(600), replace(FAST, steps=10), tmp_path / "a")
    two, log_two = fit(
        MODEL, repeating(), repeating(600), replace(FAST, steps=10, accumulate=2), tmp_path / "b"
    )
    assert log_one[-1].step == log_two[-1].step == 10
    # Same number of optimizer steps, different batches: the weights differ, both learn.
    assert not torch.equal(one.head.weight, two.head.weight)
    assert log_two[-1].validation_loss < math.log(MODEL.vocab_size)


def test_a_finished_run_can_be_loaded_for_sampling(tmp_path: Path) -> None:
    trained, _ = fit(MODEL, repeating(), repeating(600), FAST, tmp_path)
    loaded = load_model(tmp_path / CHECKPOINT)
    assert not loaded.training and loaded.config == MODEL
    x = repeating(16)[None, :]
    assert torch.equal(loaded(x), trained.eval()(x))


def test_a_run_folder_is_not_overwritten_and_a_mismatched_resume_is_refused(tmp_path: Path) -> None:
    fit(MODEL, repeating(), repeating(600), replace(FAST, steps=10), tmp_path)
    with pytest.raises(TrainError, match="already exists"):
        fit(MODEL, repeating(), repeating(600), replace(FAST, steps=10), tmp_path)
    with pytest.raises(TrainError, match="different training settings"):
        fit(MODEL, repeating(), repeating(600), replace(FAST, steps=20), tmp_path, resume=True)
    wider = replace(MODEL, width=64)
    with pytest.raises(TrainError, match="different model configuration"):
        fit(wider, repeating(), repeating(600), replace(FAST, steps=10), tmp_path, resume=True)
    with pytest.raises(TrainError, match="no checkpoint"):
        fit(MODEL, repeating(), repeating(600), FAST, tmp_path / "empty", resume=True)


def test_data_shorter_than_the_context_is_refused_before_training(tmp_path: Path) -> None:
    with pytest.raises(TrainError, match="10 validation tokens are too few for a context of 16"):
        fit(MODEL, repeating(), repeating(10), FAST, tmp_path)
    assert not (tmp_path / CHECKPOINT).exists()


def test_no_temporary_file_is_left_next_to_the_checkpoint(tmp_path: Path) -> None:
    fit(MODEL, repeating(), repeating(600), replace(FAST, steps=10), tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["best.pt", CHECKPOINT]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"steps": 0}, "steps must be at least 1"),
        ({"accumulate": 0}, "accumulate must be at least 1"),
        ({"learning_rate": 0.0}, "must be positive"),
        ({"final_lr_share": 1.5}, "final_lr_share"),
        ({"steps": 10, "warmup_steps": 10}, "warmup_steps"),
        ({"weight_decay": -0.1}, "weight_decay"),
    ],
)
def test_impossible_training_settings_are_refused(kwargs: dict[str, float], message: str) -> None:
    with pytest.raises(TrainError, match=message):
        TrainConfig(**kwargs)  # type: ignore[arg-type]


def _memorisable() -> tuple[torch.Tensor, torch.Tensor]:
    """A short random text to memorise and a different one to be judged on, so the
    validation loss turns upward while training loss keeps falling."""
    generator = torch.Generator().manual_seed(7)
    train = torch.randint(0, MODEL.vocab_size, (120,), generator=generator)
    validation = torch.randint(0, MODEL.vocab_size, (400,), generator=generator)
    return train, validation


def test_the_best_checkpoint_is_the_model_at_its_lowest_validation_loss(tmp_path: Path) -> None:
    from tiny_llm.train import BEST, load_checkpoint

    train, validation = _memorisable()
    config = replace(FAST, steps=120, eval_every=10)
    _, log = fit(MODEL, train, validation, config, tmp_path)
    best = min(log, key=lambda row: (row.validation_loss, row.step))
    assert best.step < log[-1].step  # the run really did train past its best
    assert log[-1].train_loss < best.train_loss
    state = load_checkpoint(tmp_path / BEST)
    assert state["step"] == best.step
    kept = load_model(tmp_path / BEST)
    assert evaluate(kept, validation, config) == pytest.approx(best.validation_loss, abs=1e-6)
    last = load_model(tmp_path / CHECKPOINT)
    assert evaluate(last, validation, config) == pytest.approx(log[-1].validation_loss, abs=1e-6)
    assert evaluate(last, validation, config) > evaluate(kept, validation, config)


def test_a_resumed_run_keeps_the_best_checkpoint_it_already_had(tmp_path: Path) -> None:
    from tiny_llm.train import BEST, load_checkpoint

    train, validation = _memorisable()
    config = replace(FAST, steps=120, eval_every=10)
    _, straight = fit(MODEL, train, validation, config, tmp_path / "a")
    fit(MODEL, train, validation, config, tmp_path / "b", stop_after=95)
    _, resumed = fit(MODEL, train, validation, config, tmp_path / "b", resume=True)
    assert [row.validation_loss for row in resumed] == [row.validation_loss for row in straight]
    assert (
        load_checkpoint(tmp_path / "b" / BEST)["step"]
        == load_checkpoint(tmp_path / "a" / BEST)["step"]
    )
