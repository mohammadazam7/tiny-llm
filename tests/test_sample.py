import pytest
import torch

from tiny_llm.model import ModelConfig, TinyLM
from tiny_llm.sample import filter_logits, generate

LOGITS = torch.log(torch.tensor([0.5, 0.25, 0.15, 0.07, 0.03]))


def kept(logits: torch.Tensor) -> list[int]:
    return [i for i, v in enumerate(logits.tolist()) if v != float("-inf")]


def test_top_k_keeps_the_k_highest_scores() -> None:
    assert kept(filter_logits(LOGITS, top_k=2)) == [0, 1]
    assert kept(filter_logits(LOGITS, top_k=5)) == [0, 1, 2, 3, 4]
    assert kept(filter_logits(LOGITS, top_k=99)) == [0, 1, 2, 3, 4]
    assert torch.equal(filter_logits(LOGITS, top_k=2)[:2], LOGITS[:2])  # kept scores unchanged


def test_top_p_keeps_the_smallest_set_that_reaches_p() -> None:
    assert kept(filter_logits(LOGITS, top_p=0.5)) == [0]  # 0.5 reaches 0.5 alone
    assert kept(filter_logits(LOGITS, top_p=0.6)) == [0, 1]  # 0.5 is short, 0.75 is enough
    assert kept(filter_logits(LOGITS, top_p=0.9)) == [0, 1, 2]
    assert kept(filter_logits(LOGITS, top_p=0.95)) == [0, 1, 2, 3]
    assert kept(filter_logits(LOGITS, top_p=1.0)) == [0, 1, 2, 3, 4]
    assert kept(filter_logits(LOGITS, top_p=0.01)) == [0]  # the best token always stays


def test_the_filters_do_not_depend_on_the_order_of_the_scores() -> None:
    shuffled = LOGITS[[3, 0, 4, 2, 1]]
    assert kept(filter_logits(shuffled, top_k=2)) == [1, 4]
    assert kept(filter_logits(shuffled, top_p=0.9)) == [1, 3, 4]
    assert kept(filter_logits(shuffled, top_k=3, top_p=0.6)) == [1, 4]


def test_filtering_leaves_its_input_alone() -> None:
    before = LOGITS.clone()
    filter_logits(LOGITS, top_k=1, top_p=0.5)
    assert torch.equal(LOGITS, before)


def model() -> TinyLM:
    torch.manual_seed(0)
    return TinyLM(ModelConfig(vocab_size=30, context=8, layers=1, heads=2, width=16)).eval()


def test_temperature_zero_always_takes_the_most_likely_token() -> None:
    net = model()
    out = generate(net, [1, 2, 3], 6, temperature=0)
    assert out[:3] == [1, 2, 3] and len(out) == 9
    assert out == generate(net, [1, 2, 3], 6, temperature=0)
    expected = int(net(torch.tensor([[1, 2, 3]]))[0, -1].argmax())
    assert out[3] == expected


def test_the_same_seed_gives_the_same_text_and_another_seed_does_not() -> None:
    net = model()
    a = generate(net, [5], 40, generator=torch.Generator().manual_seed(1))
    b = generate(net, [5], 40, generator=torch.Generator().manual_seed(1))
    c = generate(net, [5], 40, generator=torch.Generator().manual_seed(2))
    assert a == b != c


def test_top_k_one_is_greedy_whatever_the_temperature() -> None:
    net = model()
    greedy = generate(net, [7, 7], 10, temperature=0)
    assert generate(net, [7, 7], 10, temperature=1.7, top_k=1) == greedy


def test_generation_can_run_past_the_context_length() -> None:
    net = model()
    out = generate(net, list(range(8)), 20, temperature=0)
    assert len(out) == 28
    # Past the context only the last 8 tokens matter.
    tail = generate(net, out[12:20], 1, temperature=0)
    assert tail[-1] == out[20]


def test_a_low_temperature_repeats_itself_more_than_a_high_one() -> None:
    net = model()

    def distinct(temperature: float) -> int:
        seen = set()
        for seed in range(30):
            out = generate(
                net, [3], 1, temperature=temperature, generator=torch.Generator().manual_seed(seed)
            )
            seen.add(out[-1])
        return len(seen)

    assert distinct(0.05) < distinct(1.0) <= distinct(3.0)


def test_sampling_puts_the_model_back_in_its_mode() -> None:
    net = model().train()
    generate(net, [1], 2)
    assert net.training


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: generate(model(), [], 5), "at least one token"),
        (lambda: generate(model(), [1], 5, temperature=-1), "temperature"),
        (lambda: generate(model(), [1], -1), "max_new_tokens"),
        (lambda: filter_logits(LOGITS, top_k=0), "top_k"),
        (lambda: filter_logits(LOGITS, top_p=0), "top_p"),
        (lambda: filter_logits(LOGITS, top_p=1.5), "top_p"),
    ],
)
def test_bad_sampling_settings_are_refused(call, message: str) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError, match=message):
        call()


def test_the_penalty_divides_positive_scores_and_multiplies_negative_ones() -> None:
    from tiny_llm.sample import penalize

    logits = torch.tensor([2.0, -1.0, 3.0, 0.5])
    out = penalize(logits, [0, 1, 0], 2.0)
    assert out.tolist() == [1.0, -2.0, 3.0, 0.5]
    assert penalize(logits, [0], 1.0).tolist() == logits.tolist()
    assert logits.tolist() == [2.0, -1.0, 3.0, 0.5]  # input left alone
    with pytest.raises(ValueError, match="at least 1"):
        penalize(logits, [0], 0.9)


def test_a_strong_penalty_stops_greedy_decoding_from_repeating_a_token() -> None:
    net = model()
    out = generate(net, [1], 20, temperature=0, repetition_penalty=1e6, penalty_window=8)
    # Each new token avoids the 8 before it, so any 9 in a row are all different.
    assert all(len(set(out[i : i + 9])) == 9 for i in range(len(out) - 8))
    with pytest.raises(ValueError, match="penalty window"):
        generate(net, [1], 1, penalty_window=0)
