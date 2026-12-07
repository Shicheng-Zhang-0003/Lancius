# Python phase-out inventory

Standing rule (2026-12-06): **everything that is not explicitly
necessary in Python gets replaced with C.** Python remains only where
the dependency itself is Python-only. This file is the ledger.

## Already C (hot paths)

| Component | Where | Notes |
|---|---|---|
| All training | `examples/train_*.c`, `src/train/` | C trainers, C optimizer lib |
| Inference bridges | `alu_verify_inprocess.c`, `create_bridge.c`, `graph3d.c` | judge, creation, graph translation |
| Sparse feature predicates | `generation_2/2M/2M1/feature_accel.c` | exact rational equality, bit-exact vs Python |
| Full `verifier5.check` per-step core | `lancius_check_full` (same file) | wired into `tools/prm/verifier5.py`; struct/coef metrics stay shared Python helpers (few keys) |
| Full live feature extraction | `generation_2/2M/2M1/feature_full.c` | claimed-answer parsing, keyword matching, problem parsing, all 21 base algorithms' step arithmetic (exact rationals), acceptable finals, normalization — bit-exact vs Python over 119 cases, ~3.5× faster; Python path kept as fallback (custom params / step_idx≠−1) |
| Manual forward dot products | `examples/avx_dot.h` | AVX2/FMA asm + scalar fallback |
| Corpus evaluation | `examples/eval_batch.c` | clone-1 fast path; 8.7× vs Python loop, identical metrics |
| Teacher verdict batching | `examples/batch_verdicts.c` | used by `graph3d_train.py` target generation |
| Embedding op + backward | `src/ir`, `src/runtime`, `src/math` | builder/kernel/scatter-add/autodiff/serialization |
| PRM800K corpus extraction | `tools/prm/prm_extract.c` | every-completion featurization + X/T/G bins + meta JSON; byte-identical to `prm_extract.py` on both corpora (53,760 rows), ~20× faster; Python kept as reference oracle |
| Synthetic corpus generation | `tools/make_synthetic_corpus.c` | CPython-compatible MT19937 + gauss(), byte-identical corpus tree; Python kept as reference oracle |

## Hard-requirement Python (stays)

| Component | Why Python is required |
|---|---|
| Ollama HTTP clients (`generation_2/2M*/solve.py`, `qwen_cu.py`) | external LLM service over HTTP/JSON; orchestration glue |
| Qwen teacher loading (`generation_2/2M/2M1/bridge.py` QwenTeacher) | depends on torch/transformers (Python-only) |
| ONNX export tools (`tools/onnx/*`) | depend on Python `onnx`/`torch` libraries |
| Audit oracles (`tools/audit/*oracle*.py`) | *reference* implementations in NumPy/PyTorch by design — replacing them with C would defeat their purpose |
| Test harnesses (`stress_*.py`, `test_*.py`) | subprocess/file/assertion orchestration around C binaries |
| Dataset acquisition (`tools/data/*`, `fire_data_acquire.py`, `data_text/ruletaker*`) | external dataset APIs / NLP tooling |
| `tools/` report harnesses (`bench_complexity.py`, `bench_gen1.py`, `run_tests.py`, `report_steps.py`, `sweep_configs.py`) | experiment/report drivers over the Python algo library, subprocess orchestration around C trainers; they move only with the algo-library port (item 1 below) |
| `tools/data/vectors_to_lancius.py`, `tools/data/text_tokenizer.py` | 48-line validation stub (writes no graph by design) and a stdlib encoder used only by `audit_text_pipeline.py`; neither is a pipeline step |

## Remaining replaceable Python (ranked)

1. **Algorithm library** (`tools/prm/algos*.py`, `generation_1/I*/algos_*.py`,
   ~4.8k lines): exact-Fraction step definitions. Corpus generation is
   still Python-led (`make_candidate` defect injection per row), though
   `check()` itself is now C-accelerated (~1.4×) and the live extraction
   path for the 21 base algorithms is fully in C (`feature_full.c`).
   The ~190 extension algorithms have no C steps yet (live matching only
   covers the base 20 anyway). A full port is a multi-thousand-line
   project; do it only if corpus regeneration throughput bottlenecks.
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
