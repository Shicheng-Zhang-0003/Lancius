# Feature status and limitations

What is available, experimental or not supported, and the exact boundaries.

> Part of the V1.3-RC1 documentation set. The hub is the repository [README](../../README.md);
> the binding contract remains [KNOWN_LIMITATIONS.md](../../KNOWN_LIMITATIONS.md).

## Feature Status

Lancius `V1.3-RC1` is the release candidate of the 1.3 training-framework
line, built additively on `V1.2-Stable`, the stable release of the 1.2 cycle.
"Stable" refers to the frozen v2 model format and stable C ABI inherited from
V1.2-Stable; it does not mean every subsystem below is production-complete.
The status column is the per-area state.

The following table describes the current status of major subsystems.

| Area | Status | Notes |
|---|---|---|
| Stress testing | Available | `tools/run_stress.sh` sweeps `fuzz_lancius` seeds, repeats the deterministic suites to catch cross-invocation state leaks, enforces a per-case timeout, and treats "prints FAIL but exits 0" as a failure. Results under `stress-logs/` |
| Data loading | Development | Row-corpus datasets with deterministic shuffling, a per-row transform hook, and one-batch worker prefetch |
| Sequence packing | Development | `lancius_pack_sequences` + `lancius_pack_mask`: variable-length sequences packed into fixed rows with per-source segments and a block-diagonal causal mask |
| Dataset acquisition | Development | `tools/data/manage_datasets.py` downloads datasets with capped Python URL reads and contained archive extraction |
| Core tensor ops | Development | Add/Sub/Mul (N-dim broadcast-correct), MatMul, ReLU, Softmax (zero-sum guarded), Sum, Broadcast, Transpose |
| Vision ops | Development | Conv2D, MaxPool2D, Flatten, fused Conv2D+ReLU; `FLATTEN`/`RESHAPE` verify element equality |
| Layer library | Experimental | Composable builders and parameter-owning layers (`lancius_layers.h`): causal MHA, GQA, cross-MHA (separate K/V), MLP, pre-norm transformer and decoder blocks; `lancius_layer_t` owns its module subtree and weights; inferred reshapes keep them dynamic-shape friendly |
| Policy trainers | Development | SFT, GRPO (`train_grpo`, verifiable rewards, advantage CE + KL), DPO (`train_dpo`, preference pairs, sliced pair batch) and PPO (`train_ppo`, value head + GAE + clipped surrogate/value losses) reference loops over the framework trainer |
| Training ops | Development | N-dim broadcast reduction (`SUM_AXIS_ND`) with an exact VJP proven against central differences, batched-matmul/GELU/LayerNorm/RMSNorm backward incl. gamma/beta (finite-diff ~1e-9..1e-11), sparse token cross-entropy (`CE_TOKENS`, integer targets, ignore-index, exact VJP) and per-row NLL with advantage-weighted CE, KL-to-reference rows and GRPO/PPO/DPO objective builders plus GAE and clipped value loss, rejection sampling, weight tying, cross-attention from primitives, gradient checkpointing (bit-exact grads, 0.52x planned peak with ordered scheduling), higher-order gradients through the backward graph, per-sample gradients via seeded backward, gradient hooks, global-norm clip, XOR convergence + checkpoint-resume gates; attention/GQA/SwiGLU/RoPE backward staged (fail loud) |
| Transformer kernels | Experimental | LayerNorm, RMSNorm, GELU, RoPE, Attention (fused causal with an optional additive padding mask), composed cross-attention, KV-cache attention, SwiGLU, GQA (validated shapes; audited KV-cache prefill/decode) |
| KV-cache runtime | Experimental | Stateful cache object, FP64 or FP32 storage (contiguous; paged is FP64-only); single-sequence, batched (`[batch,max_seq,H,D]` with per-sequence lengths) and paged (on-demand block pool + block tables); one cache per attention layer; prefill/decode parity audited (attention, GQA, RoPE positions); cached-attention backward is not defined |
| Language generation | Experimental | Host-side greedy/temperature/top-k/top-p/min-p sampling with repetition/presence/frequency penalties, streaming, grammar-filtered (constrained) and judge-and-select (best-of-N), beam-search and self-consistency (majority-vote) generation loops, a decode session that introspects a saved 1-token graph and binds per-layer KV caches (attention, GQA, RoPE positions), byte-level, vocab-file and trained-BPE tokenizers, and the `lancius generate` CLI verb (ids or text); `train_generate` and `train_text_lm` train with sparse CE and generate through it. Serving and batched/paged decode are separate rows below |
| Weight interop | Experimental | safetensors read/write (`lancius_safetensors.h`): F64/F32/F16/BF16 and integer/bool tensors convert to FP64, named tensors bind into graph INPUT nodes, malformed headers fail loud; cross-checked against NumPy in `make check` |
| Distributed execution | Experimental | Hand-written TCP ring (`lancius_distributed.h`): all-reduce (sum/max/min), broadcast, barrier; trainer gradient averaging and ZeRO-1 optimizer-state sharding with a parameter gather; tensor-parallel matmul (`lancius_parallel_matmul`: output columns partitioned across ranks, slices all-gathered over the ring, exact vs the serial kernel in `audit_distributed`); loopback-audited with real forked ranks. No pipeline parallelism, no fault tolerance |
| Observability | Development | Per-op profiler (`lancius_profiler.h`, bit-identical timed execution) and a metrics recorder with JSONL and homemade TensorBoard event output (protobuf + TFRecord + CRC32C) |
| HTTP serving | Experimental | `serve_lancius`: POSIX-socket JSON server over a saved decode graph (`GET /health`, `POST /generate`, `POST /score`); hand-written HTTP/JSON; mutex-serialized session reset per request, or `--batch B [--paged BLOCK]` continuous-batching engine with per-request samplers; no auth/TLS/multi-model |
| FP32 execution | Experimental | Native FP32 forward kernels (matmul with FP64 accumulation, exact-shape add/mul, GELU, softmax, RMSNorm, fused attention) with scheduler dispatch, plus mixed-precision storage: FP32-stored activations without a native kernel still compute in FP64 (`lancius_graph_set_activation_dtype`, `lancius_ir_autodiff_mixed`), with weights/gradients/loss in FP64; backward is FP64 |
| INT8 matmul | Experimental | Homemade AVX2 int8 GEMM with int64 accumulation for quantized-weight matmul; 2D weight quantization + dynamic activation quantization; oracle-checked against int64 NumPy and bounded against FP64 |
| Stable C API | Partial | Opaque handles, widened error codes (`GRAPH_CYCLE`/`OVERFLOW`/`NUMERICAL`/`INVALID_HANDLE`); builders still cover core inference only; `read_output` FP64-only |
| Model format v2 | Development | CRC required by default (`LANCIUS_ALLOW_LEGACY_UNVERIFIED=1` opts into legacy); sparse-ID bounds |
| ONNX conversion | Experimental | Strict LeNet-class path: correct Reshape/Gemm semantics, symmetric Conv/Pool only, static batch |
| Memory planner | Development | Linear-scan liveness planning and static flat-buffer execution |
| Threadpool execution | Development | Wave-parallel execution with parity validation; `lancius_pool_wait` timeout support |
| GPU acceleration | Not supported | CPU-only runtime |
| Dynamic shapes | Experimental | Shape propagation after respecializing INPUT nodes (`lancius_node_set_input_shape` + `lancius_graph_propagate_shapes`), named symbolic dims with rollback, inferred reshape, conv/pool rules, and a per-shape memory-plan cache (`lancius_shape_cache`); literal-attribute ops validated, unsupported ops fail loud |
| Micromodels | Development | Mute-mathematician target <100M params: `train_micromodel` + `eval_verifier` + train-lib + sandbox gates |

The historical RC3.3 I6 verifier used 65 → 4096 → 2560 → 5. RC3.4 publishes
four 65 → 128 → 64 → 5 experts and the held-out continuous MAE/MSE and
expanded stress results described above.

> The v12R2 target was a mute mathematician (<100M, scores, never speaks); the
> v13 line adds creation/generation and policy optimization on top of it.

## Known Limitations

Lancius `V1.3-RC1` inherits the V1.2-Stable boundaries and narrows some: the
training framework, language generation, distributed primitives and HTTP
serving are now shipped within documented experimental scope.

Its limitations are intentional boundaries. They define what this release is
not claiming to be.

> `V1.2-Stable` remains the stable release of the runtime, model format and
> ABI; `V1.3-RC1` is additive on it. The limitations below define the
> supported scope.

The binding contract lives in one place: **`KNOWN_LIMITATIONS.md`**. It is
restated here only as essence, so the two can never drift apart:

- Edge/bare-metal inference within documented scope; stable C API covers
  the core inference workflow; v2 binary compatibility guaranteed for
  models written by v11S+; internal APIs may change.
- CPU-only, static graphs; Linux/POSIX is the target
  (verified on x86-64, aarch64 and 32-bit x86; Windows/MSVC is not a target).
  On x86-64 the default build targets AVX2/FMA with no runtime dispatch.
- The training framework, language generation, dynamic shapes, distributed
  execution and serving are experimental or development-status — each fails
  loud outside its scope; broad ONNX remains LeNet-class.
- v2 integrity required by default (`checksum == 0` rejected unless
  `LANCIUS_ALLOW_LEGACY_UNVERIFIED=1`).

The `v12R2` scope that the stable baseline completes is recorded in
`docs/v12R2_SCOPE.md` (historical, completed). The binding boundaries are in
`KNOWN_LIMITATIONS.md`.

