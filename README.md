# tiny-llm

A small GPT-style language model written in PyTorch, with every part in the open: a
byte-pair-encoding tokenizer, a decoder-only transformer, a training loop, sampling, and
scaling experiments that measure how validation loss falls as the model grows. It trains
on a laptop CPU on public-domain text.

> **Status:** milestone 4 in progress. The tokenizer, the model, the training loop and
> sampling work, and five models have been trained, compared and charted; the Attention Theater comes next.
> Every result states the hardware it was measured on.

## Why build a small one

Large models are used through an API and their internals are easy to describe and hard
to check. A model small enough to train in an afternoon on a CPU can be tested end to
end: that the attention mask really hides the future, that the learning rate schedule
does what its plot says, that a checkpoint resumes to the same loss. This project is
that model, with the tests.

## What it will contain

```mermaid
flowchart LR
    T[Public-domain text] --> B[BPE tokenizer<br/>train, encode, decode]
    B --> S[Token shards<br/>train and validation]
    S --> L[Training loop<br/>AdamW, warmup and cosine decay,<br/>gradient accumulation, checkpoints]
    M[Decoder-only transformer<br/>causal self-attention,<br/>pre-norm blocks, tied embeddings] --> L
    L --> C[(Checkpoints)]
    C --> G[Sampling<br/>temperature, top-k, top-p]
    C --> X[Scaling experiments<br/>parameters against validation loss]
```

| Part | What it does |
|---|---|
| Tokenizer | Byte-level BPE trained on the corpus; exact round trip for any text |
| Model | Token and position embeddings, causal multi-head self-attention, MLP blocks, weight tying |
| Training | AdamW, linear warmup then cosine decay, gradient accumulation and clipping, mixed precision where the device supports it, resumable checkpoints |
| Sampling | Temperature, top-k and nucleus sampling from a checkpoint |
| Experiments | The same data and budget across several model sizes, with charts in `docs/` |

## Data and tokenizer

The corpus is Tiny Shakespeare (about 1.1 MB of plays, public domain), downloaded from a
pinned commit and checked against its SHA-256 by `scripts/fetch_corpus.sh`. The last
10 percent, cut at a line break, is held out for validation, and the tokenizer is
trained on the rest only.

```bash
scripts/fetch_corpus.sh                       # data/raw/tinyshakespeare.txt
tiny-llm prepare data/raw/tinyshakespeare.txt --vocab-size 512
```

Characters per token, the tokenizer's compression, measured on the training text and on
the held-out text it never saw:

| Vocabulary | Training text | Held-out text | Time to prepare |
|---|---|---|---|
| 256 (bytes only) | 1.00 | 1.00 | 0.4 s |
| 512 | 1.96 | 1.90 | 7.4 s |
| 1,024 | 2.45 | 2.28 | 19.7 s |
| 2,048 | 2.91 | 2.59 | 40.5 s |

The gap between the two columns grows with the vocabulary: larger vocabularies learn
merges that fit the training plays more than English in general. Measured on two cores
of an Intel Xeon at 2.1 GHz with the pure Python tokenizer.

## The model

`tiny_llm.model.TinyLM` is a decoder-only transformer in about 200 lines. Token and
learned position embeddings feed pre-norm blocks of causal self-attention and a GELU MLP;
the output head shares its weights with the token embedding. Attention is written out by
hand, so the causal mask is a line of code the tests can check and the attention weights
of every layer can be read back with `model.attention(tokens)`.

```python
import torch
from tiny_llm.model import ModelConfig, TinyLM

config = ModelConfig(vocab_size=1024, context=128, layers=4, heads=4, width=128)
model = TinyLM(config)
logits = model(torch.randint(0, 1024, (8, 128)))  # (8, 128, 1024)
config.parameter_count()  # 940,800
```

The parameter count is a formula, `V*W + C*W + L*(12*W*W + 13*W) + 2*W` for vocabulary
V, context C, width W and L layers, and a test holds the model to it. With a vocabulary
of 1,024 and a context of 128:

| Layers | Heads | Width | Parameters | In the embeddings |
|---|---|---|---|---|
| 2 | 2 | 64 | 173,824 | 42% |
| 4 | 4 | 128 | 940,800 | 16% |
| 6 | 6 | 192 | 2,890,752 | 8% |
| 8 | 8 | 256 | 6,613,504 | 4% |

These are the sizes the scaling experiments will train. What the tests check before any
training: changing a token never changes an earlier prediction, attention weights above
the diagonal are exactly zero, the loss of a fresh model is close to ln(V) (a uniform
guess), every parameter receives a gradient, and one batch can be memorised.

## Training

```bash
tiny-llm prepare data/raw/tinyshakespeare.txt --vocab-size 1024
tiny-llm train --out runs/base --steps 3000 --eval-every 250
tiny-llm sample --run runs/base --prompt "ROMEO:" --temperature 0.8 --top-k 40
```

The first run: the 4-layer, 940,800-parameter model on 409,109 training tokens, batch 32,
context 128, AdamW at 1e-3 with 100 warmup steps and cosine decay. Loss is in nats per
token; a uniform guess over 1,024 tokens is 6.93.

| Step | Training loss | Validation loss |
|---|---|---|
| 250 | 4.989 | 4.158 |
| 500 | 3.901 | 3.905 |
| 1,000 | 3.441 | 3.637 |
| 1,500 | 3.136 | 3.508 |
| 2,000 | 2.926 | 3.456 |
| 2,250 | 2.835 | 3.446 |
| 3,000 | 2.694 | 3.452 |

Validation loss stops improving near step 2,000 while training loss keeps falling: the
model has started to memorise a corpus that is smaller than it is (409,109 tokens for
940,800 parameters). The best validation loss, 3.446 nats per token, is 2.18 bits per
character of held-out text. Whether dropout or a smaller model does better on the same
budget is measured [below](#smaller-larger-and-dropout).

About 0.22 seconds per step on 2 threads of an Intel Xeon at 2.10GHz (no GPU), so 3,000
steps take about 11 minutes. The full log is in
[docs/results/base-4x128.json](docs/results/base-4x128.json); its first interval was
slowed by other work on the machine, so the pace is taken from steps 250 to 3,000.

Sampled from that model with the command above (seed 0):

```text
ROMEO:
O, pardon me, for this, far as thou art.

JULIET:
Thou art but a man's son, awhile!
Romeo, thou hast more than starkness and justice
That ever a shaddowled infant death.
```

It has learned the form of a play, speaker names and a rough metre, and it invents words
("shaddowled"). At temperature 0 it falls into a loop, repeating "I would I have." between
two speakers, which is what always taking the likeliest token does to a small model.

Runs can be stopped and continued with `--resume`. A test stops a run between two
evaluations, resumes it, and checks that the weights are identical, bit for bit, to those
of a run that was never stopped.

### Smaller, larger, and dropout

Four more runs on the same data, steps and schedule, changing one thing at a time.
`tiny-llm compare` reads the run logs and prints:

| Run | Layers x width | Dropout | Parameters | Best validation | at step | Bits per character | Final training | Final gap |
|---|---|---|---|---|---|---|---|---|
| small | 2 x 64 | 0 | 173,824 | 3.689 | 3,000 of 3,000 | 2.34 | 3.457 | +0.232 |
| base | 4 x 128 | 0 | 940,800 | 3.446 | 2,250 of 3,000 | 2.18 | 2.694 | +0.759 |
| base, dropout 0.1 (best) | 4 x 128 | 0.1 | 940,800 | 3.437 | 3,000 of 3,000 | 2.18 | 3.184 | +0.253 |
| base, dropout 0.2 | 4 x 128 | 0.2 | 940,800 | 3.528 | 3,000 of 3,000 | 2.23 | 3.411 | +0.117 |
| large | 6 x 192 | 0 | 2,890,752 | 3.480 | 1,250 of 3,000 | 2.20 | 1.725 | +2.305 |

![Validation loss of the five runs against training step](docs/results/validation-loss.svg)

The chart is written by `tiny-llm compare RUN... --chart FILE`, as plain SVG with no
plotting library.

- **Larger is not better on this corpus.** The 6 x 192 model has three times the
  parameters of the base model and seven times as many as there are training tokens.
  It reaches its best validation loss, 3.480, at step 1,250 and then gets steadily worse
  while its training loss falls to 1.725: by step 3,000 its validation loss is 4.030,
  worse than the small model. Its best is also worse than the base model's best.
- **Smaller runs out of capacity, not data.** The 2 x 64 model is still improving at
  the last step and its training and validation losses stay close, but it ends 0.24
  nats behind.
- **Dropout 0.1 stops the overfitting and does not buy a better model.** Its best,
  3.437, is 0.009 below the base model's, which is too small to call from one seed.
  What changes is the shape: validation loss is still falling at step 3,000 where the
  base model peaked at 2,250, so it would be the run to train for longer.
- **Dropout 0.2 is too much for 3,000 steps.** It learns more slowly and ends at 3.528.

The best validation loss is compared, not the last, so a run is not punished for being
trained past its peak. Training loss is the mean over training steps, measured with
dropout on, so the gap column is only comparable between runs with the same dropout.
Every evaluation uses the same 20 validation batches, so differences between runs are
the models' and not the sample's; each run is one seed. The logs are in
[docs/results](docs/results). These four runs were made on 2 threads of an
Intel Xeon at 2.30GHz (no GPU) and shared the machine with other work, so their timings
are not a measure of speed.

### Scoring any text

`tiny-llm score RUN FILE...` scores a model on whole texts, every token counted once,
in windows of the model's context. On 60,000 characters each of training text and
held-out text, and on this repository's MIT licence as modern English:

| Model | Training text | Held-out text | Modern English |
|---|---|---|---|
| 4 x 128 | 1.64 bits/char | 2.04 bits/char | 5.75 bits/char |
| 6 x 192 | 1.04 bits/char | 2.40 bits/char | 5.97 bits/char |

The large model is far better on text it trained on and worse on text it has not seen,
which is the overfitting from the scaling runs measured from the other side: it has
memorised the play, it has not learned more English. Both are lost on modern prose,
where a byte-pair vocabulary built on Shakespeare splits words into many short pieces
(636 tokens for 1,070 characters, against about 2.4 characters per token on the play).
These are the last checkpoints, trained before `best.pt` was kept, and the scores are a
little worse than the logged validation loss because each window starts without
context.

### Keeping the best model

A run goes on to its last step, and the scaling runs above show that this can be well
past its best. Training now copies the checkpoint to `best.pt` every time the validation
loss is the lowest so far, next to `checkpoint.pt`, which stays the latest and is what
`--resume` continues from. `tiny-llm sample --best` samples from it. A test trains a
small model on text it can memorise, and checks that `best.pt` reproduces the lowest
validation loss in the log while the last checkpoint is worse.

### Model cards

`tiny-llm card RUN` writes the model card of a run from its log: architecture, the
corpus with its SHA-256, the training settings, the best and final losses with
perplexity and bits per character, and limits that are read from the log, not written
once. For the 6 x 192 run it says the saved model is past its best (validation loss
0.549 higher at the end than at step 1,250) and that there are 7.1 parameters per
training token; for the 2 x 64 run it says validation loss was still falling.

### How repetitive are the samples?

`tiny-llm sample --stats` also prints, on standard error, distinct-3 (different
3-word sequences over all of them) and the share of 3-word sequences that repeat an
earlier one. Mean over 5 seeds of 1,500 tokens each, prompt a newline, last checkpoint
of each run, on the CPU of this machine:

| Model | Temperature | distinct-3 | Repeated |
|---|---|---|---|
| 4 x 128 | 0 (greedy) | 0.06 | 94% |
| 4 x 128 | 0.5 | 0.97 | 3% |
| 4 x 128 | 0.8 | 1.00 | 0% |
| 6 x 192 | 0 (greedy) | 0.90 | 10% |
| 6 x 192 | 0.5 | 0.98 | 2% |
| 6 x 192 | 0.8 | 1.00 | 0% |
| Held-out text (5 chunks of 1,500 characters) | | 0.99 | 1% |

- **Greedy decoding loops in the small model**: 94% of its 3-word sequences are
  repeats, so it falls into one phrase and stays there. Greedy is deterministic, so the
  five seeds give the same sample and this row is one sample.
- **The larger model loops far less when greedy** (10%). That fits the scores above: it
  has memorised more of the training text, so its most likely continuation is a real
  passage, not a short cycle.
- **From 0.5 up, both read like the real text on this measure.** Repetition says
  nothing about whether the words make sense; it only rules out loops.

`python -m tiny_llm.diversity FILE...` gives the same two numbers for any text file,
such as a saved sample or the training text itself.

`--repetition-penalty` pushes down every token seen in the last 64 before picking the
next one (divides a positive score by the penalty, multiplies a negative one). Greedy
decoding, one 1,500-token sample per row:

| Model | Penalty | distinct-3 | Repeated |
|---|---|---|---|
| 4 x 128 | 1.0 (off) | 0.06 | 94% |
| 4 x 128 | 1.1 | 0.67 | 33% |
| 4 x 128 | 1.2 | 0.77 | 23% |
| 6 x 192 | 1.0 (off) | 0.90 | 10% |
| 6 x 192 | 1.1 | 0.98 | 2% |
| 6 x 192 | 1.2 | 0.95 | 5% |

A mild penalty breaks the small model's loop but still leaves a fifth to a third of
its 3-word sequences repeated, more than sampling at temperature 0.5 (3%). For the
larger model 1.1 is enough and 1.2 is no better. Tokens are byte-pair pieces, so the
penalty also hits common pieces such as a space before a short word.

## Honest limits

There is no GPU here. Models are a few million parameters, trained on tens of megabytes
of text. The goal is a correct, tested, measured implementation, not a model that
competes with anything.

Checkpoints from this project are the models that
[llm-inference-server](https://github.com/mohammadazam7/llm-inference-server) loads and
serves.

## Documentation

- [Design doc](docs/design.md): goals, non-goals, design, alternatives, testing plan
- [Roadmap](docs/ROADMAP.md): milestones and dates

## Development

```bash
python -m venv .venv && source .venv/bin/activate
make install
make check
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

## License

MIT
