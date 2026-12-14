# Lancius V1.3-RC1 - Training Framework

Release candidate 1 of the V1.3 line (`v1.3.0-rc1`, tag `V1.3-RC1`).
Everything here is **additive**: the v2 model format and the stable C ABI are
unchanged from V1.2-Stable.

## Why this release exists

V1.2-Stable proved Lancius can compute honestly and run static inference. V1.3
turns the same engine into a training system: you can now build a small
language model, train it with sparse targets, sample from it through a KV
cache, judge what it produced, and optimize it with policy objectives - on
CPU, in plain C, with every capability behind a gate.

## What's in it

**Training and generation**
- `CE_TOKENS` / `CE_TOKENS_ROWS` sparse cross-entropy (integer targets,
  ignore-index) with exact VJPs; `WHERE`.
- KV-cache execution for `ATTENTION` and `GQA`, batched with per-sequence
  lengths, paged block pools, FP32 storage, and RoPE positions driven by the
  cache.
- Decode sessions that introspect a saved 1-token graph, host-side sampling
  (temperature/top-k/top-p/min-p, repetition/presence/frequency penalties),
  streaming, constrained (token-DFA grammar), best-of-N, beam/ranked beam,
  MCTS, self-consistency and rejection sampling.
- Text I/O: byte-level, vocabulary-file and trained byte-level BPE
  tokenizers; `lancius generate` in the CLI.

**Policy optimization**
- GRPO, PPO-clipped and DPO loss builders; GAE; clipped value loss;
  Bradley-Terry reward loss.
- Working GRPO (0.88 -> 0.96 exact match), DPO (0.875 -> 0.953 preference
  accuracy) and PPO (0.88 -> 0.92) trainers with verifiable rewards.

**Graph, memory and precision**
- Gradient checkpointing (bit-exact grads, 0.52x planned peak with ordered
  scheduling) and higher-order gradients through the backward graph.
- Per-sample gradients via seeded backward, gradient hooks, anomaly detection.
- Mixed-precision storage (FP32/BF16 stored, exact FP64 compute), native FP32
  forward and backward kernel subsets, INT8 AVX2 GEMM, FP32 model/KV-cache
  storage.

**Scale-out**
- Dynamic shapes: propagation after INPUT respecialization, inferred reshape,
  per-shape plan cache, named symbolic dimensions with rollback.
- Distributed: hand-written TCP ring (all-reduce/broadcast/barrier),
  data-parallel trainer, ZeRO-1 optimizer-state sharding, tensor-parallel
  matmul, environment launcher.
- HTTP serving (`serve_lancius`) with continuous batching over the paged
  session.
- Interop: safetensors reader/writer, ONNX (LeNet-class), PyTorch export.
- Observability: per-op profiler, metrics with JSONL and TensorBoard-compatible
  event output.
- Layer library with parameter-owning layers and weight tying.

## Gates

The release candidate is green under the entire project battery:

- `make check` - every audit, every trainer
- `make check-long` - soak and fuzz
- `make check-sanitizers` - ASan + UBSan + LSan over the library and audits
- `make check-oracle` - NumPy / PyTorch / closed form
- `make check-physics` - IEEE / libm / CRC reference
- `make check-ubstrict` - UBSan alone, abort on first finding
- `make check-mutation` - injected defects must turn the gate red

## Boundaries

See `KNOWN_LIMITATIONS.md`. In short: CPU-only, static graphs, FP64 compute
unless a native FP32/INT8 path applies, no GPU, no tensor cores, data-parallel
and tensor-parallel primitives but no pipeline parallelism, and the stable C
API still reads FP64 outputs only.

## Upgrade notes

No model-format or ABI change: V1.2-Stable `.lancius` files load unchanged.
New opcodes were appended (ids 74-78), so older files are unaffected and newer
files need this release or later to load.
