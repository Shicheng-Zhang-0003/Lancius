# Release history

What V1.3-RC1 ships, what V1.2-Stable contained, and what changed since
V1.1-Stable.

> Part of the V1.3-RC1 documentation set. The hub is the repository [README](../../README.md);
> the binding contract remains [KNOWN_LIMITATIONS.md](../../KNOWN_LIMITATIONS.md).

## V1.3-RC1 (2026-12-14)

The training-framework release candidate. Everything is **additive**: the v2
model format and the stable C ABI are unchanged from V1.2-Stable, and the only
compatibility edge is that models using the new opcodes (74-78:
`CE_TOKENS`, `CE_TOKENS_BWD`, `WHERE`, `CE_TOKENS_ROWS`, `CE_TOKENS_ROWS_BWD`)
need this release or later. The post-RC1 working tree (2026-12-23) appends
opcodes 79 (`LOG_SOFTMAX`) and 80 (`LOG_SOFTMAX_BWD`); see
`CHANGELOG.md` `Unreleased - 2026-12-23`.

Highlights: sparse-target cross-entropy (`CE_TOKENS`, 1.2 KiB of ids instead
of 40 MiB of one-hot rows at V=32768), KV-cache execution with batched and
paged caches, decode sessions that introspect a saved graph, the sampling
stack (top-k/top-p/min-p, penalties, grammar filtering, beam/MCTS/majority),
GRPO/PPO/DPO policy trainers, gradient checkpointing (0.52x planned peak),
higher-order and per-sample gradients, mixed-precision storage, native FP32
compute subsets, dynamic shapes (first slice), the TCP ring with ZeRO-1 and
tensor-parallel matmul, HTTP serving with continuous batching, safetensors
interop, and the profiler/metrics/layer-library subsystems. Full record and
per-gate tallies:
[release notes](../releases/v13R1/GITHUB_RELEASE_V1.3-RC1.md).

## V1.2-Stable Highlights

**Cross-compiler and cross-architecture hardened.** Every translation unit in
`src/` (20) and `examples/` (47) compiles clean under an extended
strict-warning set with `-Werror` on GCC 13, 14 and 15, at both `-O1` and the
production `-O3 -mavx2 -mfma`. Clang 18 is compile-clean against its compatible
flag subset. The sources also build and run on aarch64 (43 binaries cross-built,
7 smoke binaries green under qemu-user) and compile clean under ILP32
(`-m32`). The makefile no longer assumes an x86-64 host. Details and the exact
matrix are in the
[stable release notes](docs/releases/v12R2/GITHUB_RELEASE_V1.2-Stable.md).

`v12R2` preserves the v12R1 fail-loud numerical contracts and proves Lancius can learn: every kernel, executor, gradient,
shape formula, serializer field, and converter mapping was independently
re-derived and re-executed. Plausible outputs were not accepted as proof.

### Correctness Fixes (audited, fixed, re-proven)

Each fix below was re-derived formula-by-formula and re-proven by
independent execution. The full per-batch record lives in `CHANGELOG.md`;
only the essence is stated here so this list cannot drift from it.

- **Broadcast elementwise math is now correct** (was flat-loop wrong + OOB):
  true N-dim trailing-rank broadcast in IR, scheduler, and VM.
- **Softmax zero-sum guard** (was silent `NaN`): scheduler and VM return a
  numerical error instead.
- **Model integrity is now mandatory** (was 4 zeroed bytes bypassed it):
  `checksum == 0` rejected by default, O(1) duplicate IDs, sparse-ID bounds,
  streaming weight skip.
- **Attention execution is validated** (was attending over garbage):
  cache/K/V heads/dim checks, cache-less long-context decode rejected.
- **INT8 accumulation is 64-bit** (was `int32` overflow past 132104 terms).
- **No more silent OOM** (was zeros/uninitialized tiles): error codes
  everywhere including arena and thread-local paths.
- **No more `abort()` on the execution hot paths** (was aborting counters):
  `_checked` arithmetic with error returns.

### ONNX Strictness

The converter fails loud instead of emitting silently wrong graphs:
`Reshape` `0`-copy vs `-1`-infer, `Gemm` clone-on-write with
`transA`/`alpha`/`beta` rejection, symmetric-only Conv/Pool,
symbolic-dim rejection. Details in `CHANGELOG.md`.

### Training Alignment

CIFAR-10 `[-1,1]` normalization matching PyTorch, He init on MNIST,
identity-based parameter binding, per-batch grad zeroing, `1/R`
cross-entropy scale, identity-tracked eval logits. Details in
`CHANGELOG.md`.

### I6 Verifier (historical RC3.3 release)

The I6 lineage (`I1 → I2 → I3 → I6`) keeps the proven
`65 → 4096 → 2560 → 5` verifier shape (10,771,461 parameters), warm-starts
from the I3 ALU pool, and trains four family experts with fused
cross-entropy, persistent graphs, and hard-negative mining. The cleaned
150-algorithm corpus has no unrealizable labels, feature 57 is `n_wrong`,
and the verdict is continuous (expected level under the 5-class softmax,
clipped to `(-1+1e-6, 1-1e-6)`; `-2` remains the non-logic fault sentinel).

The old MAEs were computed from argmax classes, not the continuous expected
level. The old MSE values were `MAE²`, not mean squared per-row errors. Both
claims are withdrawn. A direct saved-artifact audit across two evaluation
paths found continuous MAE ranges of 0.252607–0.258127 (algebra),
0.005315–0.010808 (calculus), 0.003623–0.012003 (linear algebra), and
0.417701–0.420918 (number theory). Every audited value misses `1e-3`.
Continuous MSE for those saved artifacts has not been re-established. The
trainer now measures expected-level MAE and true per-row MSE. The RC3.4
replacement model and its evaluation are described next. See
`generation_1/I6/README.md` and `I6_TRAINING_STATUS.md` for the release audit.

### I6 verifiers (V1.2-RC3.4)

RC3.4 publishes four fresh 65 → 128 → 64 → 5 family experts (17,029
parameters each; 68,116 across the four exports). The 233,381-row corpus
holds out whole algorithms and has zero feature-rule mismatches. Every expert
passes the held-out overall and local-step MAE and independently computed
per-row MSE gates below `1e-3`. In the expanded sweep, each expert matched
all 741,544 overall labels and 2,785,441 local-step labels; all 68,056
condition slices were exact. This measures the generated checker-feature
verdict task, not free-form math solving. Full metrics, source, checkpoints,
corpus, and case-level audit outputs are linked in `generation_1/I6/README.md`
and the RC3.4 release.

### API and harness error propagation

Widened FFI error codes (`GRAPH_CYCLE`/`OVERFLOW`/`NUMERICAL`/
`INVALID_HANDLE`), failure-propagating audit exit codes, loud
`dtype_size`/`product_shape`. Details in `CHANGELOG.md`.

### Inherited Baseline (v11S)

- Dedicated **KV-cache runtime object** with `lancius_input_3d()`, and a
  265-check transformer known-answer audit (LayerNorm, RMSNorm, GELU, SwiGLU,
  RoPE, full causal attention, KV-cache step parity, GQA). Generation demos
  were scrapped in v12R2 (mute mathematician does not speak); the kernels
  stayed as exact math primitives, and the creation line now builds
  single-sequence generation on them again (`lancius generate`,
  `train_generate`, `train_text_lm`).
- FP32 foundation: FP32 buffers, FP64-accumulation matmul kernel, scheduler
  dispatch, serialization roundtrip, and path audit. FP32 remains
  matmul-scoped.
- v2 model format with CRC32 body integrity, reserved-flag rejection, and
  fail-closed malformed-model handling.

The v2 model format remains the active development format.

Binary compatibility is **guaranteed** for v2 models written by v11S and later.

R2-1..R2-6 (learn to verify): train-lib (SGD/SGDM/AdamW), char-v1
problem encoder, micromodel bridge (loss 0.291094->0.000010),
eval_verifier harness, sandbox caps, CLI eval verb. See `CHANGELOG.md`.

## What Changed Since V1.1-Stable

### Fixed

The single record is `CHANGELOG.md` (v12R1 batches, despot truth V2/V3,
hardening batches V4/V5, despot audit V6); the machine-checked proofs are
`docs/DESPOT_TRUTH_V2.md` and `make check`.
In short: N-dim broadcast, softmax guards, mandatory CRC integrity,
validated attention, `int64` INT8, OOM errors, abort-free hot paths,
strict ONNX, training alignment, widened API codes, failure-propagating audit exits,
despot truth V2/V3 gradient and loader truth, hardening batches V4/V5
(race conditions, memory safety, quantization, portability, CLI injection,
queue use-before-init, IR NULLs, optimizer, planner align),
despot audit V6 (exact 4D broadcast backward, CE_BWD guards, VM/scheduler
NULL-deref, pool UAF, arena wrap, 32B align, mkstemp/fsync, per-channel
refuse, quantizer/optimizer/vision checks, capped fetches, tar-slip).

### Improved

- Arena failures carry error codes for downstream diagnosis.
- Bytecode VM validates registers, guards `rows*cols` overflow, and rejects
  unbroadcastable binary shapes instead of miscomputing.
- Parity scripts fail CI on divergence.
- `lancius_add/sub/mul` set `SHAPE_MISMATCH` (was silent NULL); autodiff
  clears sticky errors at entry and aborts partial graphs.

### Deferred

The following remain intentionally deferred (state as of V1.3-RC1):

- ~~per-axis N-dim broadcast grad reduction~~ — **closed in R3-1 and verified in
  V7**: `SUM_AXIS_ND` is trainable, its VJP is exact against central differences
  at ~1e-9, and it runs through every rank (see `docs/DESPOT_TRUTH_V2.md` §16)
- full FP32 operator coverage (V1.3-RC1 shipped native FP32 subsets, forward
  and backward; everything outside the subsets still computes in FP64)
- ~~FP32 KV-cache storage~~ — delivered for contiguous caches in V1.3-RC1;
  the paged cache remains FP64-only
- general ONNX converter usability beyond LeNet-class graphs
- dynamic shape execution beyond the V1.3-RC1 first slice (INPUT
  respecialization, symbolic dims, per-shape plan cache; literal-attribute ops
  and backward-graph propagation remain boundaries)
- GPU acceleration
- production-grade serving / streaming / batched generation (V1.3-RC1 ships
  `serve_lancius` with continuous batching over the paged session, callback
  streaming, and batched/paged decode; still no TLS/auth and no eviction of a
  running sequence)
- final binary compatibility guarantees

### New in Hardening Batches V4/V5 + Despot V6

V4 essence (full list in `CHANGELOG.md`):

- **Per-channel quantization** support (in addition to existing per-tensor)
- **Dequantization** support
- **Threadpool timeout** on `lancius_pool_wait` (no longer blocks indefinitely)
- **Race-condition fixes**: `kernel_conv2d_bwd_in` and MaxPool2D backward now
  use thread-local accumulators
- **CLI command-injection fix**: user paths now `fork+execvp` (no shell)
- **Serialization portability**: `uint64_t` sizing, byte swapping, CRC32
  `call_once` init
- **Build hardening**: `-Werror`, version consistency, Threads dependency

V5 essence: queue use-before-init, IR NULLs→errors, optimizer mask,
dequant scale, CE R/C, 32B split, silent lib, examples, converter 1s.

V6 essence: exact 4D broadcast backward (permute+reshape), CE_BWD guards,
conv_bwd_w/LN/RMSN guards, VM `ndim!=2`/tape/`out_reg`/shape checks,
scheduler NULL-deref/errors, pool malloc+free + errors, arena checked grow,
static 32B align + `posix_memalign`, v2 `mkstemp`/`ftello`/CONST/ROPE/scale,
v1 tmp+FP32, quantizer/optimizer/vision checks, capped fetches, tar-slip,
`.d` purge. Proven by `make check/long/sanitizers` + `probe_v6`.

