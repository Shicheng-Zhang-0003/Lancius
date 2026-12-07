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

`lancius_attention_sdpa(g, q, k, v, mask)` builds scaled
dot-product attention from primitives (batched matmul, transpose,
softmax) so it trains through existing VJPs; output matches the
fused causal `ATTENTION` op on the audit battery.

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

## Remaining boundaries (honest list)

- CPU only; no GPU backend, no distributed training.
- Static shapes and fixed batch in serialized models (unchanged).
- FP64 training precision; FP32 is matmul-scoped as before. No
  BF16/autocast/loss-scaling yet.
- No higher-order autodiff, no `vmap`, no dynamic/ragged shapes.
- KV-cache ops remain inference-only (backward fails loud).
- The framework owns cadence/state, but each *model* still supplies
  its own `step_fn` (graph execution + grad harvest) — there is no
  `nn.Module.forward` auto-differentiation; `lancius_ir_autodiff`
  remains the differentiation engine.
