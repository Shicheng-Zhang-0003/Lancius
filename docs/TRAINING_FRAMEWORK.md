# Lancius Training Framework

The training layer above the static graph compiler: modules with
named parameters, state-dict serialization, stateful optimizers
with parameter groups, LR schedulers, EMA, a row-dataset engine,
a callback-driven trainer loop, and one universal checkpoint.
Implemented in `src/train/lancius_framework.c`
(`include/lancius/lancius_framework.h`), on top of the stateless
step functions in `src/train/lancius_train.c`. Proven by
`build/bin/audit_train_framework` (53 checks, finite-difference
gradchecks included) and demonstrated end-to-end by
`build/bin/train_seq_copy` (tiny transformer LM, next-token
accuracy 1.0000 on held-out induction triples).

## Modules and state dicts

`lancius_module_t` trees own named parameters (`data` + `grad`
arrays) and buffers. Children are owned by parents; qualified
names (`"enc/W"`) address tensors across the tree.
`lancius_state_dict_save/load` writes all params and buffers
(binary format `LSD1`, self-describing names/shapes) with strict
or lenient loading. Graphs bind parameter data pointers directly
(`lancius_node_bind_external`), so module storage is the single
source of truth for weights — no per-trainer field shuffling.
For the PyTorch/Hugging Face ecosystem, `lancius_safetensors.h`
reads and writes the standard safetensors container and can bind a
named tensor straight into a graph INPUT node
(`lancius_safetensors_bind_node`), so pretrained weights do not
need a Lancius-specific conversion step.

## Mixed-precision storage

`lancius_graph_set_activation_dtype(g, LANCIUS_DTYPE_FP32)` marks every
non-INPUT/CONST node as FP32-stored, and
`lancius_ir_autodiff_mixed(g, loss, LANCIUS_DTYPE_FP32)` does the same for
the backward graph while keeping the loss and every harvested gradient in
FP64. During execution a FP32-stored op is widened to FP64, computed by
the ordinary exact kernel, and rounded back; FP64 consumers of FP32
values (gradient accumulation, the loss) are widened transparently.

The boundary is deliberate: this is *storage* mixed precision. It halves
activation memory but does not make compute faster (compute remains
FP64), and because compute is exact there is no loss scaling and no
overflow risk. Weights stay FP64, so optimizer updates are unaffected.

## Gradient checkpointing

`lancius_ir_autodiff_checkpointed(g, loss, segment)` builds the same
backward graph as `lancius_ir_autodiff` but recomputes each segment of
`segment` forward nodes just before that segment's VJPs run. Only segment
boundary activations stay live across the backward pass, trading roughly
2x forward compute for memory. The result is bit-identical: recomputation
repeats the same FP operations in the same order.

Schedule the checkpointed graph with `lancius_ir_schedule_ordered`,
which keeps waves monotone in the graph's construction order. The default
ASAP scheduler hoists recompute nodes to where their inputs are available
(early), which keeps them live until their VJPs and gives no memory win;
the checkpointing audit asserts both the win (0.52x planned peak) and the
control (1.01x under ASAP).

## Dynamic shapes

`lancius_node_set_input_shape` assigns a new shape to an INPUT and
`lancius_graph_propagate_shapes` re-derives every downstream node from its
inputs, following the same rules the builders use. Derived-shape ops
(matmul, broadcast elementwise, attention, norms, reductions, concat,
transpose, embedding, ...) simply follow; literal-attribute ops keep their
attribute and are accepted only if it still fits. Rebuild the schedule (and
the static memory plan) afterwards, and rebuild autodiff if the graph is a
training graph -- backward artifacts are not propagated. The audit uses the
builders as the oracle and additionally requires bit-identical execution
after respecialization.

## Policy optimization (GRPO)

`train_grpo` is the reference loop for the RL objectives:
`lancius_grpo_loss` = `lancius_advantage_ce` + beta * mean `lancius_kl_rows`
against a frozen reference snapshot. Each iteration samples a group of
completions per prompt from the decode session, rewards them with an exact
checker (verifiable rewards), normalizes rewards inside each group into
advantages, and trains one epoch over the sampled sequences. Only the
generated tokens carry the advantage (the prompt is conditioned on, not
optimized). The reference model is a second module tree; its forward graph
shares the token/position/mask buffers and its logits feed the policy loss as
a constant input.

Two rules this example enforces for any second graph over the same module:
bind existing parameters (`lancius_module_find_param`) instead of calling the
parameter-creating builders again, and cache child modules by name.

## Distributed (data-parallel) training

`lancius_distributed.h` is a hand-written TCP ring: rank r listens on its own
endpoint and connects to rank (r+1) % world, so `lancius_allreduce` is a ring
reduction to rank 0 followed by a ring broadcast (SUM/MAX/MIN),
`lancius_dist_broadcast` and `lancius_barrier` walk the same ring. There is no
MPI and no shared memory.

`lancius_trainer_set_distributed(tr, dist)` makes the trainer flatten every
trainable gradient, all-reduce it once, and average by world size after the
accumulation window and before clipping and the optimizer step. Because each
rank starts from the same weights and applies the same averaged update, all
ranks stay identical (the audit measures an exact match against a
single-process step on the union batch).

Launch with `tools/run_distributed.sh <ranks> <base_port> <command...>`, which
sets `LANCIUS_RANK`, `LANCIUS_WORLD`, `LANCIUS_HOSTS` and `LANCIUS_PORT_BASE`;
`lancius_dist_from_env()` builds the communicator from them. For multiple
machines, set `LANCIUS_HOSTS` to the per-rank host list and start the matching
ranks on each host.

## Optimizers and schedulers
`lancius_optimizer_t` owns per-group state (momentum and/or second
moments) and a step counter. Kinds: SGD, SGDM, Adam, AdamW.
Groups carry `lr_ratio`, decoupled weight decay, momentum/betas/
eps; gradients are read from each parameter's `.grad` array, so
any harvester (autodiff `grad_nodes`, hand kernels) can feed the
optimizer. The underlying scalar steps remain the oracle-verified
functions in `lancius_train.h`.

`lancius_scheduler_t` kinds: constant, linear, cosine,
warmup-cosine (bit-identical to `lancius_lr_warmup_cosine`),
exponential, multistep, and one-cycle. Scheduler state is part of
every checkpoint.

EMA (`lancius_ema_t`) keeps shadow copies of trainable params with
apply/restore for evaluation-time weight averaging.

## Dataset engine

`lancius_dataset_t` memory-maps a raw row file (any row size) or
wraps caller memory. `lancius_data_iter_t` iterates batches with
deterministic Fisher–Yates epoch shuffles (seeded per epoch),
sequential mode, and optional drop-last. Batch rows are gathered
into an iterator-owned contiguous buffer.

## Trainer loop and universal checkpoints

`lancius_trainer_t` owns the step cadence: zero grads at window
start → user `step_fn` (forward+backward, fills `.grad`) →
gradient accumulation scaling → global-norm clip → scheduler LR →
optimizer step → EMA update → logging callback.
`lancius_trainer_run` drives epochs over a data iterator.

`lancius_trainer_checkpoint_save/load` writes one file (`LTF1`):
module state dict, optimizer kind/step/per-group hyperparameters
and moment arrays, scheduler state, EMA shadows, RNG state, and
trainer step. Resume is bit-exact against an uninterrupted run
when the data order is (proven in the audit with a sequential
iterator). Loading validates counts, shapes, kinds, and group
totals before copying anything.

## New trainable ops (this landing)

Forward ops persist in v2 models; `_BWD` ops are training-graph
artifacts only and are rejected by the loader, as before.

| Op | Backward |
|---|---|
| `DIV` (broadcast) | composed VJP in autodiff |
| `EXP`, `LOG`, `SIGMOID` | `*_BWD` kernels |
| `CONCAT` (axis) | via `SLICE` VJPs |
| `SLICE` (axis/start/len) | `SLICE_BWD` kernel |
| `DROPOUT` (deterministic hash mask, seeded) | `DROPOUT_BWD` recomputes the same mask |
| `SWIGLU` | `SWIGLU_BWD_GATE` / `_UP` kernels (was fail-loud) |
| `ROPE` (Q-half‖K-half layout) | `ROPE_BWD` inverse-rotation kernel (was fail-loud) |
| `ATTENTION` (causal fused) | `ATTENTION_BWD_Q/K/V` kernels (was fail-loud) |
| `GQA` | `GQA_BWD_Q/K/V` kernels (was fail-loud) |
| `SOFTMAX` | generalized from 2-D to N-D last-axis (builder, scheduler, backward) |
| `CE_TOKENS` (integer targets) | `CE_TOKENS_BWD` softmax-minus-onehot kernel, mean over valid rows |
| `WHERE` (select) | mask VJPs: `where(cond,g,0)` / `where(cond,0,g)` |

`lancius_attention_sdpa(g, q, k, v, mask)` builds scaled
dot-product attention from primitives (batched matmul, transpose,
softmax) so it trains through existing VJPs; output matches the
fused causal `ATTENTION` op on the audit battery.

## Worked example: `train_generate` (sparse CE -> KV-cache generation)

`train_seq_copy` predicts one-hot targets and cannot sample. `train_generate`
closes that loop with the generation line:

1. **Sparse loss.** The same 2-layer LM is trained with
   `lancius_cross_entropy_tokens(g, logits, ids, ignore_index)`, where
   `ids` is `[B*S,1]` integer-valued doubles. There is no `[B*S,V]`
   one-hot tensor, so target memory is the vocabulary factor smaller
   (at V=32768, 1.2 KiB instead of 40 MiB for a 160-row batch).
2. **Held-out evaluation.** Teacher-forced greedy accuracy is measured on
   the induction positions (3 of 5; the first two are unpredictable by
   construction, so the all-position ceiling is 0.625).
3. **Decode graph.** After training, a separate 1-token graph is built
   from the same parameter buffers (`lancius_module_find_param` +
   `lancius_node_bind_external`). It is saved with the v2 writer, reloaded,
   and passed to `lancius_decode_session_create`, which finds the token and
   position inputs, the `[1,V]` output, and every `ATTENTION` node, then
   binds one `lancius_kv_cache` per layer. No model-format change and no
   sidecar metadata are needed.
4. **Generation.** `lancius_generate` drives the decode graph one token at
   a time with greedy/temperature/top-k/top-p sampling. The gate requires
   64/64 token parity against teacher-forced greedy decode and >= 0.95
   exact copy accuracy from a 3-token prompt.
5. **CLI.** The same saved graph runs outside the trainer:
   `lancius generate model.lancius --prompt 9,1,8 --tokens 3` (add
   `--temp`, `--top-k`, `--top-p`, `--seed`, `--eos` as needed). The verb
   prints token ids; there is no tokenizer yet. A deterministic fixture
   path (`audit_creation_ops --write-decode-fixture`) lets
   `tools/audit/audit_cli_generate.sh` gate the verb without retraining.

`train_generate` runs in ~20 seconds at the default 4 epochs and is part
of `make check`. The sampler is host-side on purpose: decoding policy is
a session property, not a trained weight, so changing it never requires
re-exporting a model.

## Worked example: `train_text_lm` (real text in, text out)

`train_generate` uses a synthetic copy task. `train_text_lm` runs the same
stack on a real corpus with a byte-level vocabulary (no tokenizer file
needed):

1. It reads up to 128 KiB of `data_text/prm800k_phase1_train.jsonl`
   (any file works via `--file`) and cuts random 65-byte windows.
2. A 2-layer transformer LM is trained with `CE_TOKENS` over byte ids.
3. Held-out bits per byte are measured on windows from the held-out tail
   (uniform is 8.0; the gate requires <= 5.0, and 2 epochs reach ~1.8).
4. The 1-token decode graph is saved, reloaded, introspected into a decode
   session, and sampled for 56 bytes with temperature/top-k/top-p.

Output is bytes, so it doubles as the reference for `lancius generate
--bytes`: the CLI and the library session share `lancius_decode_logits_fn`.

## Worked example: `train_create_judge` (create and judge in one model)

`train_create_judge` is one model with two heads:

- The body is a normal transformer stack with a causal mask. Two heads sit
  on top: a **creation head** (`[D,V]`, next-token logits at every position,
  sparse `CE_TOKENS` loss) and a **judgement head** (`[D,1]` on the last
  position, `lancius_bce_with_logits` loss). Both losses are summed into one
  root, so one autodiff pass trains both abilities and the shared body.
- Rows are equations `[a, '+', b, '=', c, EOS]`, 80% valid and 20%
  corrupted, labelled valid/invalid. The creator is deliberately imperfect
  so that the judgement head sees invalid examples during training.
- After training, a 1-token decode graph is saved and reloaded. It contains
  both heads: the creation logits are the unique `[1,V]` root the session
  uses for sampling, and the judgement logit is read after each step.
- For every `(a,b)` prompt the gate samples `--candidates` continuations,
  scores each one with the judgement head, and keeps the best. It requires
  judge accuracy >= 0.95, best-of accuracy >= 0.9, and best-of >= raw.

This is the whole loop on one model: create, recognise, rerank.

Still fail-loud by design: KV-cache read/write backwards
(inference-only cache semantics), listed in `KNOWN_LIMITATIONS.md`.

## Worked example: `train_seq_copy`

A 2-layer transformer LM (embedding + learned positions,
decomposed SDPA attention, RMSNorm, GELU MLP, LM head) trained
end-to-end through this framework on an induction/copy task:
module params registered by name, AdamW + warmup-cosine schedule,
shuffled dataset iterator, EMA maintained, universal checkpoint
saved, and the forward graph exported to `.lancius`. Held-out
next-token accuracy 1.0000 (chance 0.0625) at the default
30-epoch setting.

## Exact-structure primitives

`include/lancius/lancius_exact.h` (`src/train/lancius_exact.c`) adds seven
exact-rational primitives beside the FP64 training path: generator-first
sampling/verification, idempotent exact projection layers, basis/support
prediction with exact linear solve, exact-predicate decision-tree gates,
orbit canonical form/section/conjugator, exact residual games (dense
reward = exact badness drop), and unique normal forms with injective
Cantor rank/unrank. Rationals are reduced int64 numerator/denominator
pairs with 128-bit intermediates; out-of-range results report
`LANCIUS_ERROR_OVERFLOW` and never wrap. The neural side still proposes,
ranks, and chooses through the normal module/optimizer/graph path; exact
code accepts, solves, repairs, or rejects. `examples/train_exact6.c` trains
all seven and `examples/audit_exact_train.c` (193 checks) gates their
contracts in `make check`. The 2MC6 research phase mirrors the seven
contracts in Python (`generation_2/2MC/2MC6/`, 2256 tasks, 5 seeds,
162-check gate on a clean tree).

## Remaining boundaries

- CPU only; no GPU backend, no distributed training.
- Static shapes and fixed batch in serialized models (unchanged).
- FP64 training precision; FP32 is matmul-scoped as before. No
  BF16/autocast/loss-scaling yet.
- No higher-order autodiff, no `vmap`, no dynamic/ragged shapes.
- KV-cache ops remain inference-only (backward fails loud); cached
  attention has no defined backward. The cache is single-sequence,
  FP64-only, one cache per layer, with no paging/continuous batching.
  Both `ATTENTION` and `GQA` can decode against a cache; RoPE nodes in a
  decode session share their layer's cache so positions advance.
- Generation is a host-side callback loop (`lancius_generate`) plus the
  single-sequence `lancius generate` CLI verb, not a serving engine: no
  streaming API, batched decode, beam search, or tokenizer/text I/O yet.
- The framework owns cadence/state, but each *model* still supplies
  its own `step_fn` (graph execution + grad harvest) — there is no
  `nn.Module.forward` auto-differentiation; `lancius_ir_autodiff`
  remains the differentiation engine.
