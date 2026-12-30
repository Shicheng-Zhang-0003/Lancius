# Lancius V1.3-RC1 Known Limitations

This document defines the explicit boundaries of the V1.3-RC1 release candidate
(the V1.2-Stable boundaries remain in force unless a later entry narrows them).

A stable release is not defined by having every feature. It is defined by
having a clear and reliable contract — what is supported, what is
experimental or deferred, and what is intentionally unclaimed.

## Supported

-   CPU inference execution
-   Static graph execution
-   Stable C API
-   Core tensor operations
-   Selected transformer inference operators
-   Serialization and runtime loading

## Experimental or Deferred

The following areas are intentionally not considered stable:

-   GPU acceleration
-   Dynamic shape execution
-   Distributed execution
-   Full training ecosystem beyond the landed CPU/static framework (`docs/TRAINING_FRAMEWORK.md`)
-   GGUF export pipeline

## Training Status

Lancius V1.3-RC1 ships the training-framework line — sparse-target LM
training, KV-cache generation, and policy optimization — as this release's
centerpiece, with the reference trainers running inside `make check`. It
remains a development preview, not production-grade training infrastructure.

### Trainer step size divided by `pe` twice (fixed; effect recorded)

The legacy `train_verifier5.c` and `train_gen1.c` trainers build
`mean((logits - onehot)^2)`, whose VJP is `(2/pe)*(z-T)` with
`pe = rows*NCLASS`. Their old step also multiplied the learning rate by
`2/pe`, applying that batch factor twice and making the update scale as
**1/rows²**. The PRM framework trainer now uses mean-row softmax CE directly.

Measured on the 3-class verifier, same data and LR, 25 epochs:

| batch | shipped (`LR*2/pe`) | fixed (`LR*C/2`) |
|---|---|---|
| 64 | 0.4913 | 0.5055 |
| 256 | 0.4821 | 0.5030 |
| 1024 | **0.3306** (chance) | **0.5155** |

At batch 1024 the historical shipped step was `2.1e-8` per parameter per
step, leaving the model at chance and *below* the 0.4418 majority baseline.
The `lr_eff = LR * NCLASS/2` correction scales the MSE residual update to
`LR/rows * (z-T)`; it does not turn it into a CE gradient. The old batch-size
measurements document that scaling defect. `tools/prm/ref_prm.c` now mirrors
the PRM trainer's actual CE objective and mean-row gradient.

Note what the fix does **not** do: `C/2` matches the *step form*, not the
*gradient*. The MSE-on-logits VJP and a true CE gradient differ by the softmax
Jacobian, which is input-dependent, so no constant converts one into the other.
Both trainers minimising mean-MSE-on-logits also cap the achievable CE at
`ln(1 + (C-1)/e)` (~0.555 for C=3) because the MSE optimum is a hard one-hot
logit vector, not a calibrated distribution.

**Resolved (superseded).** `examples/train_verifier.c` is now the canonical
verifier trainer and sidesteps this entire class of defect: it trains the
framework's own fused softmax cross-entropy (`lancius_cross_entropy`, exact VJP
`((sum(y)*softmax)-y)/R`, simplifying to `(softmax-y)/R` for normalized
targets), reads the loss every step, clips global grad norm, and uses
the framework's `lancius_lr_warmup_cosine`. Gradient-checked against central
differences (worst scale-relative error < 1e-7). `train_verifier5.c`,
`train_gen1.c` and `train_prm_verifier.c` are legacy and superseded by it; a
corpus consumed by the new trainer must carry a `corpus.hdr` (FEAT, NCLASS,
NTRAIN, NTEST) and graphs are built once per run (persistent training graph,
buffers bound by pointer).

### I6 verifier status and scope

RC3.3's 65 → 4096 → 2560 → 5 warm-started experts are historical release
artifacts; their old continuous MAE/MSE target claim was withdrawn. V1.2-Stable
ships the V1.2-RC3.4 release's I6 results: a new sparse input schema, fresh
initialization, and algorithm-held-out evaluation. Its four experts pass the
held-out `1e-3` gates and the expanded generated-condition sweep; test scores
and measured limits are recorded in `generation_1/I6/README.md`.

- **Synthetic labels.** Training labels come from the generator's
  injected-defect derivations, not human-written proofs. The scale and
  machinery are validated; real-world grading accuracy is not claimed.
- **Semantic inputs.** The current I6 schema uses coordinates 50, 53, 55,
  57, 59, 60, and 61; all other coordinates are zero. It represents exact
  checker-derived predicates, not general proof understanding.
- **Ordinal verdict.** The continuous verdict is the expected level under
  the 5-class softmax, clipped to `(-1+1e-6, 1-1e-6)`; it is not a calibrated
  probability. `-2` is the non-logic fault sentinel, not a truth value.
- **Family routing.** The four experts are routed by the algorithm-to-family
  map stored in the corpus metadata (`A` IDs), not by an input feature.
- **Normalizer.** The current I6 scaler is fit on training algorithms only
  and stored at `corpus_verified/mu_sd.txt`. It is separate from the legacy
  I1–I3 `mean_rel` scaler.
- **Model size.** RC3.4 uses 65 → 128 → 64 → 5, 17,029
  parameters per expert. It remains a research micromodel, not a production
  serving stack.

## Backend Support

Primary supported environment:

-   Linux
-   x86_64 CPU

Additional architectures verified:

-   aarch64 (GCC `gcc-aarch64-linux-gnu` 14.2.0): full sources compile clean at
  the extended strict flag set; 43 ARM64 binaries cross-built; 7 smoke binaries
  pass under qemu-user.
-   x86 32-bit ILP32 (GCC `-m32`, GCC 14.4.0): 67/67 translation units compile
  clean at the extended strict flag set.

Windows/MSVC is not a target; POSIX (`pthread.h`, `unistd.h`) is assumed.

## Fatal Invariants

The following conditions are guaranteed to abort the process.
They represent internal memory-safety invariants that are NOT
reachable through the stable C API (builders, loaders, and stable
API validate before reaching them):

-   Tensor ndim exceeds 4 (max rank violation)
-   Tensor element count overflows or exceeds 100,000,000
-   Tensor byte count exceeds 800,000,000

All user-reachable errors (unsupported ops, shape mismatches,
malformed models) return error codes via `lancius_set_error()`
and do NOT abort.

## Narrow-scope components

-   Bytecode VM: 2D MLP ops only (`MATMUL/ADD/SUB/MUL/RELU/
    BROADCAST/SOFTMAX/SUM`); anything else fails `compile` with NULL.
-   ONNX converter: 9 ops only
    (`Conv/Relu/MaxPool/Flatten/MatMul/Add/Reshape/Gemm/Transpose`);
    anything else raises instead of emitting partial graphs.
    Conv with `dilations!=1`/`group!=1`/`auto_pad!=NOTSET` raises;
    MaxPool with `pads!=0`/`dilations!=1`/`ceil_mode!=0`/`auto_pad` raises.
    MatMul is 2D-only (N-D batch would silently collapse — rejected by scope).
-   safetensors interop is conversion-only (`lancius_safetensors.h`):
    every tensor is read into a fresh FP64 buffer, so there is no zero-copy
    F32/BF16 view and no mmap of huge checkpoints. The reader is strict
    (duplicate names, overlapping or out-of-bounds ranges, unknown dtypes
    and size mismatches are rejected) and single-threaded. It moves weights,
    not architectures: you still build the graph yourself.
-   Converter: Reshape carries the data input only (shape tensors never
     emitted; 1D helpers would be unloadable); Relu/Add/Flatten/MatMul
     ndim follows data rank; `allowzero=1` explicit-0 and `0+-1` mixes
     raise. Micromodels accept any feat 1..64 (distill 16-dim loads).
     Bare `make` builds all (`.DEFAULT_GOAL := all`; depfiles trailed).
     Quantizer: 4D conv weights and 2D weights that are only ever the right
    operand of a MATMUL; all-zero weights stay FP64.
    Per-tensor and per-channel quantization supported; dequantization
    supported. INT8 Add is row-bias (`[1,N]+[R,N]`) only; other INT8
    broadcasts fall through to exact FP64 broadcast, never miscompute.
-   `lancius_read_output` (stable API): FP64 outputs only; FP32/INT8
    outputs report `UNSUPPORTED_OP`.
-   v2 models always carry non-zero CRC32; files with `checksum == 0`
    are rejected by default (set `LANCIUS_ALLOW_LEGACY_UNVERIFIED=1` to
    load legacy pre-hardening files). Saver never emits 0.
-   Degenerate denominators fail loud: all-`-inf` softmax/CE rows,
    attention/KV/GQA `NaN` denominators, and degenerate LayerNorm/RMSNorm
    variances return `NUMERICAL` instead of values; fully-masked zero-sum
    attention rows emit zeros for causal safety.
-   `lancius_matmul` builds 2D-only graphs (the executor is 2D); N-D inputs
    fail at build time instead of silently dropping batch dims at execution.
-   Broadcast follows trailing-rank (NumPy) semantics for `ADD`/`SUB`/`MUL`;
    incompatible shapes are rejected, never read out of bounds.
-   Autodiff: `SUM` (any 1..4-D via `broadcast_to_shape`), `SUM_AXIS0/1`,
    `SUM_AXIS_ND` (any axis, any 1..4-D), `RESHAPE` VJPs exact. N-dim
    partial broadcast reduction (e.g. `[2,1,4]` vs `[2,3,4]`) reduces per
    axis via `SUM_AXIS_ND` (was fail-loud). `MATMUL_BATCHED` backward is
    exact via the batched transpose. `GELU`/`LayerNorm`/`RMSNorm` backward
    exact incl. gamma/beta grads (finite-diff ~1e-9..1e-11). Transformer
    attention/GQA/SwiGLU/RoPE backward is implemented (finite-diff
    proven in `audit_train_framework`); only KV-cache backward still
    **fails loud** (returns NULL) — staged scope, not silent. BROADCAST
    backward reduces over broadcast dimensions. See
    `docs/DESPOT_TRUTH_V2.md`.
-   GELU is tanh-approx (GPT-2/BERT variant; measured max deviation 4.74e-04, rms 1.42e-04 vs erf-exact), not erf-exact.
-   Norm eps pinned to `LANCIUS_NORM_EPS=1e-5`; not per-node tunable.
-   Optimizer moments are caller-owned arrays (the train lib is stateless:
    no alloc/I/O by contract); the training framework
    (`lancius_framework.h`) owns them optionally via optimizer objects
    and persists them in universal checkpoints. Weight checkpoints persist via v2 models
    and resume bit-consistently (`audit_train_converge` proves resume
    matches uninterrupted 1e-9; `audit_train_framework` proves the
    universal-checkpoint resume). Global-norm clipping covers multi-tensor
    grad lists; per-tensor clip unchanged.
-   Trainers exit 1 on raw `NaN/>1000/<0` and on accuracy ≤ chance (10%);
    `make check` does not run `train_mnist/cifar10` (green says nothing
    about their convergence); LR parity across PyTorch/C batch/scale gaps
    is unproven by design.
-   `conv_bwd_w critical` FP-sum order is last-bit nondeterministic (training only).
-   Bytecode VM materializes `CONST` nodes at execute time; graphs mixing
    `CONST` with computed ops execute identically to the scheduler on the
    2D MLP subset.
-   `tools/onnx/export_lancius_onnx.py` refuses `checksum == 0` files unless passed
    `--allow-legacy` (mirrors the C loader default).
-   Operator (`./lancius`): `quickstart`/`status`/`models`/`demo`/`doctor`/`eval` are
    informational or self-contained; `train` shells only fixed binaries,
    user paths always exec without a shell. Long trains (cifar10, hours)
    are confirmed interactively in the TUI.

-   Stable handles carry magic tags; wrong-type/stale/destroyed handles
    return `INVALID_HANDLE`. Tensor handles are magic-tagged wrappers
    borrowed from their graph (graph must outlive tensors; destroy
    invalidates all). Forged pointers fail loud; use-after-graph-free
    remains caller-UB by contract.
-   Bytecode VM sets error codes on every reject (OOM vs corrupt tape
    distinguishable); `pool_wait` timeout reports `LIMIT`/`INTERNAL`.
-   KV-cache, save paths, layernorm/rmsnorm/attention/GQA workers, and
    conv overflow guards all report through the error channel (no silent
    success); OpenMP worker errors propagate via shared flags.
-   `conv2d_bwd`/`conv2d_bwd_w`/`maxpool2d_bwd` builders + executors verify grad
    N/C/H_out/W_out (wrong-shaped grads rejected, never silently wrong).
-   RoPE `2*head_dim` overflow guarded; `tools/data/vectors_to_lancius.py` raises
    `ValueError` (no `assert`).

## v12R1 hardening batches V5/V6 — boundary impact only (enumeration in `CHANGELOG.md`)

-   V5 (2026-09-30): no scope change; 12 correctness fixes within existing
    boundaries.
-   V6 (2026-10-01): no scope change; 45 correctness fixes. Notable
    boundaries tightened: VM is 2D-only (`ndim!=2` rejected); broadcast
    backward exact at every rank via `SUM_AXIS_ND` (the "still no
    `SUM_AXIS_ND`" note here was stale: R3-1 added the op and V7 §16.4 made
    its VJP reachable and proved it against central differences);
    `CE_BWD` requires 2D + scalar grad; v2 per-channel save refused
    (format unchanged); static plan path requires 32B-aligned base
    (bump path aligns internally); `CONST` 1..4-D and `ROPE` now persist.

## Philosophy

Limitations are documented intentionally to prevent unsupported
assumptions.


## Gate scope (V7, V9 deltas)

These are the boundaries of the *evidence*, not of the code. A property not
listed as proven here is not proven; the default assumption is "unchecked".

Proven by `make check-oracle` against NumPy / torch autograd / hand-derived
closed form / central differences (306 total on the 2026-12-23 post-RC1
tree: 52 kernels + 45 graph + 185 train-lib + 11 conv2d + 13 reductions/softmax;
290 total on the V1.3-RC1 tree, 0 skipped with torch present;
`oracle_gate.sh` fails if torch present but skips>0):

- Every pure kernel: matmul, FP32 matmul, conv2d (two stride/pad settings),
  INT8 conv, LayerNorm and RMSNorm forward and all backwards, GELU forward and
  backward, SwiGLU, RoPE, causal attention, GQA, KV-cache attention
- Every graph-level op: softmax, softmax backward (`dx = y*(dy - sum(dy*y))`
  against torch autograd on ordinary and saturated rows, plus the two
  structural properties a wrong axis or a missing `dot` subtraction breaks),
  cross-entropy, MSE, `ADD`/`SUB`/`MUL`
  broadcast at 2-D/3-D/4-D, `SUM_AXIS_ND` on every axis of every rank,
  `MATMUL_BATCHED`, permute, `CONV2D_BWD`, `CONV2D_BWD_W`, `MAXPOOL2D` and its
  backward, fused conv+relu
- The trainers: SGD, SGDM, AdamW (against `torch.optim.AdamW`), global-norm
  clip, both LR schedules
- The full autodiff VJP set of a two-layer tanh MLP, against torch autograd and
  against central differences on the same objective
- V9: CE corrupt-label NUMERICAL + INT8-matmul scale NUMERICAL pinned by
  `temp/despot-v9/` reproducers (NaN now loud, valid targets torch-exact)

Proven by `make check-sanitizers` (ASan + UBSan + LeakSanitizer over the
**instrumented library**, every audit):

- No heap or stack error, no undefined behaviour, no leak in any gate binary
- V9: 28/28 (`test_diamond_memory`, `train_verifier_head` added; `distill`
  standalone documented, not omitted silently); 2026-12-23 tree: 42/42
  (`SAN_AUDITS` list is the source of truth)

Proven by `make check-ubstrict` (UBSan alone, `-fno-sanitize-recover=all`):

- No signed-integer overflow, shift error, bad float-to-int conversion,
  misaligned or out-of-bounds access in any gate binary
- V9: 28/28 (`fuzz_lancius`, `test_path_bg`, diamond added; the V9 note
  said 29 -- the sweep's own AUDITS list has 28 members and is the truth);
  2026-12-23 tree: 33/33 clean (`ubstrict_sweep.sh` AUDITS list is the truth)

Proven by `make check-mutation`:

- The 2026-12-23 run injected 20 attempts: **19 caught, 0 survived, 1
  verified behaviourally neutral, 0 skipped** (four stale targets were
  repaired in `tools/audit/mutation_test.sh`). The V1.3-RC1 recorded run
  made 20 attempts: 15 caught, 0 survived, 1 neutral, and 4 skipped
  pre-existing coverage gaps. Tallies move with the tree as mutation targets
  do; the per-run and per-mutation record is `docs/DESPOT_TRUTH_V2.md`
  §16/§20 and the release notes.

**V9 contract tightenings (no format break, additive API only):**

- Saves are v2-only: v2 refusal returns -1 with cause preserved (was silent
  v1 downgrade with lost per-channel scales). Legacy v1 writer kept as
  explicit `lancius_graph_save_v1_legacy` opt-in, never implicit.
- Handles carry a per-process secret cookie + owner graph: forged/cross-graph
  handles return `INVALID_HANDLE` (was magic-only forgery).
- VM has a bounded form `lancius_vm_execute_checked(prog,ins,out,out_len,scratch)`
  requiring `out_len>=out_elements` else `LIMIT` (was unbounded `memcpy`);
  trailing `HALT` no longer falsely fails.
- Planner returns NULL on any error (was partial plan + sticky error).
- CLI `--topk 1..100`, display scans at most 100k cols (was 1..1M `O(topk*C)`).
- Python: open+`fstat`+capped reads; inflate capped at 8GB (was TOCTOU +
  unbounded disk-fill).

**Not proven, and therefore not claimed:**

- ONNX conversion beyond LeNet-class graphs, GPU paths,
  multi-process or multi-threaded *user* code, and the FP32 path beyond matmul
- Performance. Throughput is now *measured* by `make bench_kernels`
  (`examples/bench_kernels.c`, median of 7 after a warm-up, FLOP formula and
  thread environment printed beside every rate) and the numbers are recorded
  in `docs/DESPOT_TRUTH_V2.md` §21. It is not a gate and it makes no claim
  about any other framework; a kernel rate supports comparison only against
  a stated baseline and workload. Still unchecked: end-to-end training throughput at model scale,
  and any comparison against torch/TF on the same hardware.

## Softmax backward had no external oracle (closed, V10)

`lancius_softmax_bwd` was reachable through autodiff and exercised indirectly
wherever an MLP trained, but no external oracle compared it against torch
autograd: no probe dumped a softmax backward, and `softmax_out2.bin` -- which
looks like a gradient by name -- is the *shifted forward output* written for
the shift-invariance probe. That hole is closed by the `softmax backward` block
in `tools/audit/graph_oracle_dump.c` (ordinary and saturated rows) and the
matching block in `graph_oracle.py`, which pins `dx = y*(dy - sum(dy*y))`
three ways: the two structural properties a wrong axis or a missing `dot`
subtraction breaks (each row of dx sums to 0; adding a constant to dy leaves dx
unchanged), the closed form, and torch autograd. Recorded rather than deleted,
because the fact that a limitation existed and was found by inspection -- not
by a failing test -- is the part worth keeping.

`conv_oracle.py`, `math_oracle.py` and `trainlib_oracle.py` additionally require
PyTorch and have no NumPy fallback, because torch is the independent engine for
those layers; a NumPy reimplementation of SGD checked against a NumPy
reimplementation of SGD would agree with itself.

## Creation/generation line (landed in V1.3-RC1)

The training system can train a token LM with sparse targets and generate
from it through audited KV-cache decode. The exact boundary:

-   `CE_TOKENS` targets are integer-valued doubles in `[0, classes)` or the
    node's `ignore_index`. Non-integer ids, out-of-vocabulary ids,
    non-finite logits, and batches with zero valid rows return `NUMERICAL`;
    they are never silently skipped. The loss is the mean NLL over valid
    rows. The VJP is `(softmax - onehot) * grad_out / valid_rows`.
-   `CE_TOKENS_BWD` is a training artifact: the saver may write it, the v2
    loader rejects it like every other backward-only op.
-   `WHERE` requires exact-shape `cond/a/b` operands (broadcast explicitly
    with `lancius_broadcast_to_shape`). The condition carries no gradient.
-   Sampling is host-side (`lancius_sampling.h`), deterministic per seed with
    xorshift64*, and not thread-safe; use one sampler per generation thread.
    Temperature <= 0 means greedy and ignores top-k/top-p/min-p (history
    penalties still apply). `lancius_generate_stream` delivers tokens through
    a callback; `lancius_generate` is the callback-free wrapper.
-   `lancius_generate` is a single-sequence callback loop. It re-feeds the
    whole sequence if the caller rewinds; it does not batch, stream, or
    maintain the KV cache itself.
-   KV-cache decode is FP64 or FP32 (contiguous single/batched caches; the
    paged cache is FP64-only) and needs one cache per attention layer.
    The scheduler appends on prefill when `q_seq == kv_seq` and on decode
    when `q_seq == 1`; RoPE positions are taken from the cache during decode.
    `ATTENTION` and `GQA` share this contract (a GQA cache stores KV heads).
-   The token-DFA grammar (`lancius_token_dfa`) is a dense [states, vocab]
    table with a 64M-entry cap. `lancius_token_dfa_compile` builds it eagerly
    from a character DFA, so an ambiguous grammar can exceed the state cap
    (a loud LIMIT, not a partial grammar). There is no JSON-schema or CFG
    schema front-end beyond the plain JSON value grammar
    (`lancius_json_char_dfa`, nesting bounded by the requested depth) and
    token strings are capped at 1024 bytes. Dead-end states are errors, not stops.
-   The layer library (`lancius_layers.h`) has both pure builders and
    parameter-owning `lancius_layer_t` objects (which own a module subtree).
    It has no dropout, activation checkpointing, BatchNorm, recurrent or MoE
    layers, and cross-MHA is the composed path (slower than a fused kernel).
    A layer's module must not be destroyed twice (by the layer and its owner).
-   Self-consistency (`lancius_generate_majority`) is sequential and
    single-threaded, caps at 1024 samples, and relies on the caller's answer
    extractor (the runtime has no notion of a task's answer format).
-   The RL objectives (`lancius_grpo_loss`, `lancius_ppo_loss`,
    `lancius_dpo_loss`) are single-batch loss builders. `train_grpo`,
    `train_dpo` and `train_ppo` are reference loops around them. The PPO
    driver is PPO-clip only: no KL controller, no advantage recomputation per
    minibatch (old log-probs are fixed per rollout), no reward-model training
    format beyond the judge example, and no preference dataset format (DPO
    pairs are generated in the example). Weight tying is manual: create the alias, bind both graph
    inputs to the shared buffer, and accumulate (not overwrite) gradients for
    the alias.
-   `lancius_kl_rows` computes KL(softmax(p) || softmax(q)) as
    sum p (log p - log q) using softmax-then-log, so it is finite only while
    logit gaps stay in the underflow range; extreme logits can produce
    0 * -inf. Rejection sampling (`lancius_rejection_sample`) draws and scores
    candidates sequentially, single-threaded, with one sampler.
-   Cross-attention is composed (`lancius_cross_attention_sdpa`): heads are
    unrolled into separate matmul/softmax nodes at build time (capped at 256
    heads), so it is slower and larger than a fused kernel would be.
-   Fused masked attention (`lancius_attention_masked`) takes an additive
    [seq,seq] mask broadcast over heads, always combined with the causal mask
    (it is not a bidirectional mode), and `GQA` has no mask operand. A mask
    bound to a KV cache is rejected: cached padding would corrupt the
    history.
    Enabling the cache changes append state, so an execution must not be
    retried after a failed append without resetting the cache.
-   Batched decode exists at the API level (`lancius_kv_cache_create_batched`,
    `lancius_decode_session_create_batched`, `lancius_generate_batched`): the
    cache keeps independent per-sequence lengths and every sequence advances
    one token per step. The paged cache (`lancius_kv_cache_create_paged`)
    allocates blocks on demand and returns them on slot reset, and
    `serve_lancius --batch B [--paged BLOCK]` runs continuous batching over
    it. There is no eviction of a *running* sequence, no beam search in the
    batched engine (beam search is host-side, `lancius_generate_beam` in
    `lancius_decode.h`), no FP32 *paged* cache (contiguous caches are FP64 or
    FP32), and a finished row keeps its slot until the engine reuses it.
-   `lancius_decode_session_create` inspects the graph rather than reading
    names: it needs one unconsumed rank-2 `[1,V]` output, a token-id operand
    of an EMBEDDING whose weight has `V` rows, and either a second
    (position) embedding or an explicit `max_seq`. If the vocabulary size
    equals the position-table size, the two embeddings are ambiguous and
    creation fails loud. Only 1-token attention nodes are accepted.
-   Backward through cached attention is not defined. KV-cache
    `READ`/`WRITE` opcodes still fail loud in autodiff; training uses the
    ordinary attention VJPs.
-   Cache boundaries: the paged cache is FP64-only (contiguous caches are
    FP64 or FP32) and there is no GPU cache. Batched decode, the paged cache,
    continuous batching (`serve_lancius --batch`), and callback streaming
    (`lancius_generate_stream`) exist as described above; what remains absent
    is eviction of a *running* sequence and any streaming transport beyond
    the callback (the HTTP server answers per request, Content-Length only).
    `lancius generate` is a single-sequence
    CLI over the decode session; it prints token ids unless `--vocab` or
    `--bytes` is given. The tokenizer only encodes/decodes (byte level or a
    static vocabulary file, or a trained byte-level BPE with rank-ordered
    merges): there is no SentencePiece/WordPiece support, and BPE training is a
    naive O(corpus * merges) loop meant for small corpora.
-   FP32 compute exists for a subset only (forward: exact-shape add/sub/mul,
    GELU, softmax, RMSNorm, tanh/exp/sigmoid, batched matmul/transpose, fused
    attention, matmul; backward: relu/gelu/tanh/exp/log/sigmoid/softmax VJPs,
    attention dQ/dK/dV and matmul). Broadcast elementwise, attention with a
    mask or cache, GQA, the norms' backward and the rest still compute in
    FP64. Mixed precision beyond that subset is storage-only
    (`lancius_ir_autodiff_mixed`): FP32 activations are widened and computed
    in FP64, so memory drops but speed does not improve. There is no BF16/FP16 compute path, no tensor-core
    path, and no loss scaling (none is needed while compute is FP64). The
    FP32 KV cache is still unsupported.
-   Gradient checkpointing (`lancius_ir_autodiff_checkpointed`) recomputes
    segments and must be paired with `lancius_ir_schedule_ordered` to reduce
    memory; with the default scheduler the recompute is hoisted and saves
    nothing. It trades forward compute for memory, and the segment size is
    caller-chosen (no automatic policy).
-   Sequence packing is a data utility: it builds packed rows and the
    isolating mask, but the loader stays single-threaded (no worker
    prefetch) and the mask is dense O(row^2).
-   Dynamic shapes are a first slice: shapes are re-derived after INPUT
    respecialization (`lancius_graph_propagate_shapes`), but the schedule and
    any static memory plan must be rebuilt for the new shape, there is no
    per-shape cache, and ops with literal shape attributes (literal reshape
    targets, slice lengths, broadcast targets) still reject a respecialization
    they no longer fit (use `lancius_reshape_infer` for a flatten whose leading
    dim follows the input). Backward graphs are not propagated: rebuild
    autodiff per shape, and bind INPUT data before differentiating (autodiff
    snapshots the pointers). `lancius_shape_cache` is FIFO (not a perfect LRU)
    and returns borrowed plans valid until eviction.
-   Higher-order gradients work only when the first-order VJP is composed of
    forward ops; a VJP that uses a backward artifact (tanh, gelu, relu,
    softmax, norms, attention) is refused with INVALID_MODEL. Third order is
    not audited.
-   Distributed execution is data-parallel (with ZeRO-1 optimizer-state
    sharding) plus a tensor-parallel matmul primitive, over a blocking TCP ring
    (`lancius_distributed.h`): all-reduce is a ring reduction plus broadcast
    (O(world) hops, not tree-optimal). The tensor-parallel matmul
    (`lancius_parallel_matmul`) partitions output columns across ranks and
    all-gathers the slices over the ring; `audit_distributed` proves it exact
    against the serial kernel. There is no fault tolerance,
    elasticity, checkpoint sharding, or pipeline parallelism, and the
    gate runs on loopback (multi-host is supported by the API but not
    exercised in CI). After averaging every rank holds identical weights, so
    only rank 0 needs to save a checkpoint.
-   Serving (`serve_lancius`) is a single-model, single-process HTTP/1.1
    server: Content-Length bodies only, no TLS, no authentication, no
    keep-alive, no request queue depth beyond thread-per-connection, and one
    decode session serialized by a mutex. It is a local inference endpoint,
    not a production gateway.
