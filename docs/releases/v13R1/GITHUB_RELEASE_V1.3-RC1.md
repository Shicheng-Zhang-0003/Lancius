# Lancius V1.3-RC1 - Training Framework

**Release candidate 1 of the V1.3 line.** Version `v1.3.0-rc1`, tag `V1.3-RC1`,
internal milestone `v13R1`.

Lancius is a lightweight C machine-learning compiler and runtime for
bare-metal inference and static graph execution. V1.3 adds the other half:
a training framework that can build a small language model, train it with
sparse targets, sample from it through a KV cache, judge what it produced,
and optimize it with policy objectives - on CPU, in plain C, with every
capability behind a standing gate.

Everything here is **additive**. The v2 model format and the stable C ABI are
unchanged from V1.2-Stable: existing `.lancius` files load unchanged, and the
only compatibility edge is that models containing the new opcodes (74-78)
need this release or later.

---

## Highlights

### Train and generate
- **Sparse-target cross-entropy** (`CE_TOKENS`, `CE_TOKENS_ROWS`, `WHERE`):
  integer targets instead of one-hot rows. At V=32768 a 160-row batch stores
  1.2 KiB of ids instead of 40 MiB of one-hot targets.
- **KV-cache execution** for `ATTENTION` and `GQA`: prefill appends the
  prompt, decode appends one token, RoPE positions come from the cache.
  Caches are single-sequence, batched with independent per-sequence lengths,
  paged (on-demand block pool with block tables), and FP64 or FP32.
- **Decode sessions** that introspect a saved 1-token graph - no model-format
  change - and bind one cache per attention layer, sharing it with the
  layer's RoPE nodes so decode rotations use the absolute position.
- **Sampling** (`lancius_sampling.h`): deterministic xorshift64* with greedy,
  temperature, top-k, top-p (renormalized nucleus) and min-p decoding, plus
  HF-style repetition/presence/frequency penalties, streaming callbacks,
  grammar/logits filtering, best-of-N with a judge, beam search, verifier-
  ranked beam, MCTS with a value model, self-consistency (majority vote) and
  rejection sampling.
- **Text I/O**: byte-level, vocabulary-file and trained byte-level BPE
  tokenizers; the `lancius generate` CLI verb (ids or text).

### Policy optimization
- **Objectives**: GRPO (advantage CE + beta * KL to reference), PPO-clipped
  surrogate, DPO pairwise preference, GAE, clipped value loss, Bradley-Terry
  reward loss - all graph compositions with ordinary VJPs.
- **Trainers**: GRPO (0.88 -> 0.96 exact match), DPO (0.875 -> 0.953
  preference accuracy) and PPO (0.88 -> 0.92) with verifiable rewards.

### Graph, memory and precision
- **Gradient checkpointing**: segment recomputation with bit-identical
  gradients; planned peak 0.52x with the insertion-ordered schedule.
- **Higher-order gradients** through the backward graph (second derivatives of
  x^3 and x^4 exact; VJP artifacts refused loudly).
- **Per-sample gradients** via seeded backward, **gradient hooks**, and
  **anomaly detection** that names the first non-finite node.
- **Mixed-precision storage**: FP32 or BF16 stored activations with exact FP64
  compute and no loss scaling; weights, loss and harvested grads stay FP64.
- **Native FP32 compute subsets** (forward and backward): exact-shape
  add/sub/mul, GELU, softmax, RMSNorm, tanh/exp/sigmoid, batched
  matmul/transpose, fused attention, attention dQ/dK/dV, plus FP32 matmul
  with FP64 accumulation. The composed SDPA chain runs fully in FP32.
- **INT8**: homemade AVX2 GEMM with int64 accumulation, 2D matmul-weight
  quantization, and the existing INT8 Conv2D path.

### Scale-out
- **Dynamic shapes**: shape propagation after INPUT respecialization,
  inferred reshape, conv/pool rules, a per-shape memory-plan cache, and named
  symbolic dimensions with rollback. Training graphs respecialize end to end
  (loss bit-identical, gradients to 1e-12).
- **Distributed**: hand-written TCP ring (all-reduce sum/max/min, broadcast,
  barrier, no MPI), data-parallel gradient averaging, **ZeRO-1 optimizer-state
  sharding** with parameter gather, **tensor-parallel matmul**, and an
  environment launcher (`tools/run_distributed.sh`).
- **HTTP serving** (`serve_lancius`): POSIX-socket JSON server over a decode
  graph with `/health`, `/generate`, `/score`, continuous batching over the
  paged session, and a mutex-guarded session reset per request.
- **Interop**: safetensors reader/writer (F64/F32/F16/BF16/I*/BOOL, strict
  header validation, bind-by-name into graph INPUTs), ONNX (LeNet-class) and
  the PyTorch export script.
- **Observability**: per-op profiler (bit-identical timed execution) and a
  metrics recorder with JSONL and TensorBoard-compatible event output
  (protobuf + TFRecord + CRC32C, no TensorFlow).
- **Layer library**: composable MHA, GQA, cross-MHA (separate K/V), MLP,
  transformer and decoder blocks, plus parameter-owning `lancius_layer_t`
  objects and weight tying.

---

## New public modules

| Header | Purpose |
|---|---|
| `lancius/lancius_op_registry.h` | One metadata row per opcode (name/arity/rank/flags) |
| `lancius/lancius_sampling.h` | Sampler, generation loops, RL rollout helpers |
| `lancius/lancius_decode.h` | 1-token decode session, scored sequences, beam/MCTS |
| `lancius/lancius_tokenizer.h` | Byte-level / vocab-file / BPE tokenization and training |
| `lancius/lancius_losses.h` | BCE, margin, GRPO/PPO/DPO, KL rows, GAE, value/reward losses |
| `lancius/lancius_safetensors.h` | safetensors reader/writer |
| `lancius/lancius_grammar.h` | Token DFA, character DFA, JSON grammar, token-DFA compiler |
| `lancius/lancius_layers.h` | Layer builders and parameter-owning layers |
| `lancius/lancius_profiler.h` | Per-op timing |
| `lancius/lancius_metrics.h` | Metrics recorder + TensorBoard event writer |
| `lancius/lancius_distributed.h` | TCP ring communicator and collectives |
| `lancius/lancius_shape_cache.h` | Per-shape memory-plan cache |

## New opcodes

| Id | Op | Notes |
|---|---|---|
| 74 | `CE_TOKENS` | Sparse (integer-target) mean NLL, persistable |
| 75 | `CE_TOKENS_BWD` | Training artifact |
| 76 | `WHERE` | Elementwise select, persistable |
| 77 | `CE_TOKENS_ROWS` | Per-row NLL `[R,1]`, persistable |
| 78 | `CE_TOKENS_ROWS_BWD` | Training artifact |

Post-RC1 working tree (unreleased, 2026-12-23): appends 79 `LOG_SOFTMAX`
(persistable) and 80 `LOG_SOFTMAX_BWD`; models containing them need that
tree or a later release.

---

## Gates

Every claim above is a claim about a gate, and the release candidate is green
under the entire project battery:

### `make check` (all passing)
| Audit | Checks |
|---|---|
| Creation line (`audit_creation_ops`) | **1111** |
| Training framework | **94** |
| Train backward (incl. higher-order, per-sample, hooks) | **62** |
| Dynamic shapes (incl. symbols, packing, static-plan execution) | **117** |
| Distributed (collectives, DP step, ZeRO-1, tensor parallel) | **31** |
| FP32 / BF16 / INT8 (`audit_fp32_path`) | **70** |
| Mixed precision | **35** |
| Checkpointing | **16** |
| Layer library | **30** |
| Profiler + anomaly detection | **19** |
| Metrics / TensorBoard events | **28** |
| Transformer known-answer | **265** |
| Known-answer / regression / fault injection / V7 hardening | 165 / 49 / 13 / 346 |
| Train convergence / SUM_AXIS_ND | 12 / 21 |
| Stable API lifetime | 27 |

Trainers: `train_generate` (induction 1.0, copy 1.0, parity 1.0),
`train_text_lm` (1.8192 bits/byte vs 8.0 uniform), `train_create_judge`
(judge 1.0, best-of 1.0 vs raw 0.92), `train_grpo` (1.0 vs 0.88),
`train_dpo` (0.9531 vs 0.875), `train_ppo` (0.92 vs 0.88).

### Across the board
- `make check-long`: soak + fuzz, stress 4/4, 500/500 fuzzed graphs.
- `make check-sanitizers`: ASan + UBSan + LSan over the library and every audit.
- `make check-oracle`: **52/52** kernel checks against NumPy/PyTorch/closed
  form, 45/45 graph, 169/169 train-lib, conv and math oracles green, 0 skipped.
- `make check-physics`: **56 checks, 0 failures** against an independent
  IEEE/libm/CRC reference.
- `make check-ubstrict`: **33 clean, 0 findings** (UBSan alone, abort on first).
- `make check-mutation`: **15 caught, 0 survived**, 1 neutral, 4 skipped
  (pre-existing coverage gaps, documented).

---

## Boundaries

CPU-only and AVX2-targeted, static graphs, FP64 compute unless a native
FP32/INT8 path applies, no GPU or tensor cores, no BF16 *compute* (storage
only), FP32 KV cache only for contiguous caches (paged is FP64), data-parallel
and tensor-parallel primitives without pipeline parallelism, and the stable C
API still reads FP64 outputs only. Full list: `KNOWN_LIMITATIONS.md`.

## Upgrade notes

- No model-format or ABI change; V1.2-Stable `.lancius` files load unchanged.
- New opcodes are appended (74-78); files using them need V1.3-RC1 or later.
- The CLI now reports `v1.3.0-rc1` / `V1.3-RC1`.

## Reproducing

```sh
make -j"$(nproc)"
make check && make check-long && make check-sanitizers && \
make check-oracle && make check-physics && make check-ubstrict && \
make check-mutation
```
