# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## [Unreleased]

### Added
- `tiny-llm sample --repetition-penalty` and `sample.penalize`: push down tokens seen in
  the last 64 before picking the next.
- `tiny-llm sample --stats` and `tiny_llm.diversity`: distinct-3 and the share of repeated
  3-word sequences in a sample, to show when decoding falls into a loop.
- `tiny-llm score RUN FILE...`: nats per token, perplexity and bits per character on
  whole texts, every token counted once.
- The model card says whether the model at the best step was kept as `best.pt`.
- Training keeps `best.pt`, the checkpoint at the lowest validation loss so far, and
  `tiny-llm sample --best` samples from it.
- `tiny-llm card RUN`: a model card generated from the run's log, with limits derived
  from the log (past its best or still improving, parameters per training token).
- `tiny-llm compare --chart FILE`: the validation curves of the runs as one SVG, drawn
  without a plotting library, with each run's best evaluation marked.
- `tiny-llm compare`: reads the logs of several runs and prints parameters, the best
  validation loss and its step, bits per character and the final gap, refusing runs
  trained on different data.
- Scaling results: 2 x 64 and 6 x 192 models and dropout 0.1 and 0.2 on the base model,
  with their logs in `docs/results`.
- The training loop (`tiny-llm train`): AdamW with decay on matrices only, warmup and
  cosine decay, gradient clipping and accumulation, seeded evaluation, and checkpoints
  that resume a run exactly.
- Sampling (`tiny-llm sample`) with temperature, top-k and nucleus filtering.
- The first trained model's loss curve and a sample, with the run log in
  `docs/results/`.
- `TinyLM`, a decoder-only transformer with causal multi-head self-attention, pre-norm
  blocks and tied embeddings, and `ModelConfig` with a parameter-count formula the
  tests hold the model to. `model.attention(tokens)` returns the attention weights of
  every layer.
- Byte-level BPE tokenizer: train, encode, decode, save and load. Merges never
  cross a word boundary, and any text round-trips exactly through encode and decode.
- `tiny-llm prepare`: Tiny Shakespeare fetched at a pinned commit and checked against
  its SHA-256, split into training and held-out text before the tokenizer is trained,
  and written as uint16 token shards.
- Project foundation: package layout, CI, contribution and security guides, design doc
  and roadmap.

### Changed
- PyTorch is now a dependency. Development tools moved from an extra to a dependency
  group, so `requirements-dev.lock` covers the tools and the CPU-only PyTorch build is
  installed separately.

### Fixed
- `Tokenizer.load` turns a corrupt or malformed file into a `TokenizerError` instead of a
  raw JSON or type error, and `decode` refuses negative token ids, which used to decode
  silently as tokens counted from the end of the vocabulary.
