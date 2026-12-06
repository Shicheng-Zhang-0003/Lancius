# Python phase-out inventory

Standing rule (2026-12-06): **everything that is not explicitly
necessary in Python gets replaced with C.** Python remains only where
the dependency itself is Python-only. This file is the ledger.

## Already C (hot paths)

| Component | Where | Notes |
|---|---|---|
| All training | `examples/train_*.c`, `src/train/` | C trainers, C optimizer lib |
| Inference bridges | `alu_verify_inprocess.c`, `create_bridge.c`, `graph3d.c` | judge, creation, graph translation |
| Sparse feature predicates | `generation_2/2M1/feature_accel.c` | exact rational equality, bit-exact vs Python |
| Full `verifier5.check` per-step core | `lancius_check_full` (same file) | wired into `tools/prm/verifier5.py`; struct/coef metrics stay shared Python helpers (few keys) |
| Manual forward dot products | `examples/avx_dot.h` | AVX2/FMA asm + scalar fallback |
| Corpus evaluation | `examples/eval_batch.c` | clone-1 fast path; 8.7× vs Python loop, identical metrics |
| Teacher verdict batching | `examples/batch_verdicts.c` | used by `graph3d_train.py` target generation |
| Embedding op + backward | `src/ir`, `src/runtime`, `src/math` | builder/kernel/scatter-add/autodiff/serialization |

## Hard-requirement Python (stays)

| Component | Why Python is required |
|---|---|
| Ollama HTTP clients (`generation_2/2M*/solve.py`, `qwen_cu.py`) | external LLM service over HTTP/JSON; orchestration glue |
| Qwen teacher loading (`generation_2/2M1/bridge.py` QwenTeacher) | depends on torch/transformers (Python-only) |
| ONNX export tools (`tools/onnx/*`) | depend on Python `onnx`/`torch` libraries |
| Audit oracles (`tools/audit/*oracle*.py`) | *reference* implementations in NumPy/PyTorch by design — replacing them with C would defeat their purpose |
| Test harnesses (`stress_*.py`, `test_*.py`) | subprocess/file/assertion orchestration around C binaries |
| Dataset acquisition (`tools/data/*`, `fire_data_acquire.py`, `data_text/ruletaker*`) | external dataset APIs / NLP tooling |

## Remaining replaceable Python (ranked)

1. **Algorithm library** (`tools/prm/algos*.py`, `generation_1/I*/algos_*.py`,
   ~4.8k lines): exact-Fraction step definitions. Corpus generation is
   still Python-led (`make_candidate` defect injection per row), though
   `check()` itself is now C-accelerated (~1.4×). A full C port is a
   multi-thousand-line project; do it only if corpus regeneration
   throughput becomes the bottleneck again.
2. **AFDE/CU orchestration logic** inside the `solve.py` files beyond
   the bridges (evidence arithmetic, family scoring, chat loops):
   genuinely glue, but the *logic* portions could move into the C
   bridges incrementally (oracle labeling already did).
3. **Historical generation glue** (`run_big_*.py`, `orchestrate_*.py`,
   `fabric_*.py`): subprocess/process management around C trainers.
   Frozen historical scripts; port only if revived.
4. **`graph3d_train.py` encode loop**: per-row ctypes encode calls
   (cheap C calls, Python loop); batch-encode in C if profiling ever
   shows it above noise.

## Rule for new work

New hot or repeated computation lands in C first. Python is for IO,
external services, reference oracles, and glue — nothing else.
