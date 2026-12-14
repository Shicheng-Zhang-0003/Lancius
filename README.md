<!-- SECTION:HEADER -->
# Lancius V1.3-RC1

## Vibe Coded Industries Production 3

> **New here?** [`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md) is the
> canonical guide to how a model is defined, processed, executed, trained and
> proved correct — pipeline stage by stage, the operation set and its
> conventions, and the verification discipline. The full documentation map is
> [`docs/INDEX.md`](docs/INDEX.md).
> **Public release:** `V1.3-RC1` (GitHub tag `V1.3-RC1`)
> **Internal line:** `v13R1` (`LANCIUS_VERSION_STRING` is `v1.3.0-rc1`)
> **Status:** Release candidate for the training framework line. The v2 model format and the stable C ABI are unchanged from V1.2-Stable; every addition is additive.

Lancius is a lightweight C machine-learning compiler and runtime focused on
bare-metal inference, static graph execution, memory planning, and low-level
runtime control - now with a complete small-model training framework.

**V1.3-RC1 (training framework).** Additive over V1.2-Stable: sparse-target LM
training and generation (`CE_TOKENS`, `WHERE`, per-row NLL), the decode/sampling
stack (KV cache with batched and paged modes, decode sessions, text and
grammar-constrained generation), policy optimization (GRPO/PPO/DPO objectives,
GAE, reward losses, beam/ranked/MCTS search, GRPO/PPO/DPO trainers), dynamic
shapes, distributed execution (TCP ring, data parallel, ZeRO-1, tensor-parallel
matmul), HTTP serving, safetensors interop, BF16/FP32/INT8 execution subsets,
mixed-precision storage, gradient checkpointing and higher-order autodiff. See
`docs/releases/v13R1/GITHUB_RELEASE_V1.3-RC1.md`.

`v11S` was the first stable release of the Lancius 1.1 cycle. `V1.2-Stable`
is the stable release of the 1.2 cycle: it consolidates the `v12R2` work
(learning, numerical correctness, loader integrity, execution contracts) and
the `V1.2-RC3.x` model line, and hardens the tree for cross-compiler and
cross-architecture builds.

Every translation unit in `src/` and `examples/` compiles clean under an
extended strict-warning set with `-Werror` on GCC 13, 14 and 15, and the
sources build and run on aarch64. The 1.2 cycle also added the unified trainer,
the I6 compact verifier family and the I7 wide verifier configuration.

The RC3.3 I6 headline remains withdrawn: it used argmax labels for MAE and
`MAE²` for MSE. RC3.4 computes continuous MAE and per-row MSE independently.
Its 100% stress accuracy applies to the generated checker-feature verdict
task, not general math solving; see `generation_1/I6/README.md` for scope and
limits. The V1.2-Stable release notes are
[`docs/releases/v12R2/GITHUB_RELEASE_V1.2-Stable.md`](docs/releases/v12R2/GITHUB_RELEASE_V1.2-Stable.md).
<!-- /SECTION:HEADER -->

<!-- SECTION:RELEASE_IDENTITY -->
## Release Identity

| Internal Version | Public Version | Release Type |
|------------------|----------------|--------------|
| `v12R2` (`v1.2.0`) | `V1.2-Stable` | **Stable release** of the 1.2 cycle |

Lancius uses the following internal milestone progression:

```text
S → R1 → R2 → R3 → S
```

Where:

- `S` is a stable release
- `R1` is the first development milestone after the previous stable release
- `R2` is the second development milestone, where new subsystems begin becoming independent
- `R3` is the freeze, hardening, and bug-hunting milestone
- the next `S` is the stable release candidate

`v12R2` is the second development milestone of the v12 cycle (the R2 phase
in R-series numbering), built on the `v11S` stable baseline via `v12R1`.
`V1.2-Stable` closes the cycle: it consolidates `v12R2` and the
`V1.2-RC3.x` point releases into the stable 1.2 release.

> This is a stable release.
> The v2 model format and the stable C ABI are unchanged since `V1.1-Stable`;
> v2 models written by `v11S` and later load unchanged.

**RC3.x model line (starts at `V1.2-RC3.1`; final point `V1.2-RC3.4`).**
The RC3.x point releases updated model, dataset, and training/runtime
behavior. RC3.4 corrected training losses, clipping, and numerical edge cases
in `src/` without a model-format or stable-API break. `V1.2-Stable` includes
those corrections. Per-release asset provenance lives in `MANIFEST.md` and
the notes under `docs/releases/v12R2/`; the consolidated history is
`CHANGELOG.md`.
<!-- /SECTION:RELEASE_IDENTITY -->

<!-- SECTION:HIGHLIGHTS -->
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

`v12R2` keeps v12R1 numerical honesty and proves Lancius can learn: every kernel, executor, gradient,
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

### I6 Flagship Verifiers (V1.2-RC3.4)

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

### API and Harness Honesty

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
<!-- /SECTION:HIGHLIGHTS -->

<!-- SECTION:WHATS_CHANGED -->
## What Changed Since V1.1-Stable

### Fixed

The single record is `CHANGELOG.md` (v12R1 batches, despot truth V2/V3,
hardening batches V4/V5, despot audit V6); the machine-checked proofs are
`docs/DESPOT_TRUTH_V2.md` and `make check`.
In short: N-dim broadcast, softmax guards, mandatory CRC integrity,
validated attention, `int64` INT8, OOM errors, abort-free hot paths,
strict ONNX, training alignment, widened API codes, honest audit exits,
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

The following remain intentionally deferred:

- ~~per-axis N-dim broadcast grad reduction~~ — **closed in R3-1 and verified in
  V7**: `SUM_AXIS_ND` is trainable, its VJP is exact against central differences
  at ~1e-9, and it runs through every rank (see `docs/DESPOT_TRUTH_V2.md` §16)
- full FP32 operator coverage (transformer math ops and decode are FP64-only)
- FP32 KV-cache storage
- general ONNX converter usability beyond LeNet-class graphs
- dynamic shape execution
- GPU acceleration
- production serving / streaming / batched generation (single-sequence token
  generation exists and is gated through `lancius generate`; see
  `train_generate` and `lancius_sampling.h`)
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
<!-- /SECTION:WHATS_CHANGED -->

<!-- SECTION:BUILDING -->
## Building

Lancius is primarily built with GNU Make.

### Requirements

- C11-compatible compiler with OpenMP: GCC (13, 14, 15 tested) or Clang
  (18 compile-clean). OpenMP is a hard build dependency.
- GNU Make, or CMake 3.15+
- Linux/POSIX (`pthread.h` and `unistd.h` are used; Windows/MSVC is not a
  target)
- Python3 + NumPy for `make check-oracle` (hard requirement: `kernel_oracle.py`/`graph_oracle.py` import NumPy at module scope); PyTorch CPU for the full 276/276 evidence (`pip install --index-url https://download.pytorch.org/whl/cpu torch`; conv/math/trainlib layers have no non-circular NumPy fallback)

On Debian/Ubuntu-like systems:

```bash
sudo apt install build-essential libcurl4-openssl-dev zlib1g-dev python3-numpy
pip install --index-url https://download.pytorch.org/whl/cpu torch
```

Cross-compilation needs the matching cross toolchain and the target's OpenMP
runtime, for example `gcc-aarch64-linux-gnu` plus
`libgomp` for the target. CMake cross builds additionally need a toolchain
file so `CMAKE_SYSTEM_PROCESSOR` reflects the target.

On x86-64 the default build enables `-mavx2 -mfma`; the resulting binary
requires an AVX2-capable CPU (there is no runtime CPU dispatch). To target
baseline x86-64, remove those two flags. The makefile derives the SIMD flags
from `$(CC) -dumpmachine`, so a non-x86 cross compiler does not receive them.

### Build with Make

From the repository root:

```bash
make clean
make
```

This builds (everything lands under `build/` — binaries in `build/bin`, the
static library in `build/lib`, object files and depfiles in `build/obj`; the
repo root stays clean):

- `build/lib/liblancius.a`
- `build/bin/` — internal examples, audit binaries, test binaries

For a parallel build:

```bash
make -j$(nproc)
```

`make help` prints the full map of binaries and gates; `make env` prints an
eval-able `export PATH=...build/bin` line so `lancius`, `train_verifier` and
friends can be run by bare name:

```bash
eval $(make env)
```

### Build with CMake

A CMake build is also available:

```bash
cmake -B build
cmake --build build
```

The Makefile remains the canonical build path for running the full validation
suite. Both build systems were verified under GCC 14 and 15, producing
`liblancius.a` and `liblancius.so`.

### Cross-compilation

The makefile derives its target from the compiler, so a cross build is the same
command with `CC` overridden:

```bash
make CC=aarch64-linux-gnu-gcc -j"$(nproc)"
```

This was verified end to end: 43 ARM64 binaries cross-built and 7 smoke
binaries ran clean under qemu-user. The source tree also compiles clean under
ILP32 (`gcc -m32`). See the
[stable release notes](docs/releases/v12R2/GITHUB_RELEASE_V1.2-Stable.md) for
the full matrix.

### Optional Python Tooling

Python is not required to build or run the core C runtime.

It is only needed for optional ONNX interoperability workflows:

```bash
python3 -m pip install onnx onnxruntime numpy
```
<!-- /SECTION:BUILDING -->

<!-- SECTION:VALIDATION -->
## Validation

Lancius `V1.2-Stable` uses a layered validation suite. The stable release was
gated on GCC 13 and re-run inside official GCC 14 and GCC 15 containers, plus
real aarch64 and ILP32 (`-m32`) builds. Every gate below passed on GCC 13, 14
and 15.

The minimum development gate is:

```bash
make check
```

The stronger pre-hardening gates are:

```bash
make check-long
make check-sanitizers
```

### Core Validation

```bash
make check
```

This runs the primary regression and correctness suite, including:

- arena stress testing
- malformed model rejection
- serialization roundtrip tests
- finite-difference gradient checking
- stable C API / FFI audit
- threadpool parity audit
- NaN / Inf injection audit
- memory planner audit
- diamond-graph memory audit
- flash attention audit
- modern transformer kernel audit
- known-answer correctness audit
- regression hardening audit
- transformer known-answer audit
- FP32 path audit
- fault-injection audit
- despot truth probe (broadcast values, cross-rank broadcast, diamond
  pooled parity, cross-entropy NUMERICAL contract)
- internal x-ray audit (mini-CNN execution, softmax normalization)
- race-condition audits (conv2d bwd_in, MaxPool2D bwd thread-local accumulators)
- quantization audits (per-channel quant, dequant roundtrip)
- serialization portability audit (uint64_t, byte swapping, CRC32 call_once)
- CLI security audit (fork+execvp, no shell injection)
- N-dim reduction audit (per-axis sums 1..4-D, broadcast training exactness)
- norm/activation/batched backward audit (finite-diff ~1e-9..1e-11)
- training convergence audit (XOR solve, determinism, checkpoint resume)
- V7 hardening audit (346 checks, H1-H9): sticky-error contract per op, softmax /
  cross-entropy / attention stability at |logit| up to 1e5, arena 32B alignment
  across sweeping sizes (4KB..1MB, mmap/heap boundary), the alignment cap, INT8 quantizer scale exactness and
  round-trip error bound, conv+relu fusion shape guard, a representative op
  table, the `broadcast_to_shape` contract at every rank plus its v2 round-trip,
  and INT8 64-bit accumulation proven at 204800 taps
- V9 hardening (despot V9, 2026-10-09): CE NaN/negative-target NUMERICAL,
  INT8-matmul scale NUMERICAL, v2-only saves, v1 trunc-leak + LIMIT, handle
  secret cookies + owner checks, pool_submit NULL_PTR, VM checked execution
  + trailing-HALT fix, planner fail-closed, Python TOCTOU + inflate caps,
  CLI topk 1..100. See `CHANGELOG.md` + `docs/DESPOT_TRUTH_V2.md` §20.

Every audit in the gate propagates failures through its exit code: a green
`make check` means every check passed, not just that binaries ran.

### Long Validation

```bash
make check-long
```

This extends the core suite with longer-running adversarial tests, including:

- soak fuzzing
- deterministic fuzz execution

### Sanitizer Validation

```bash
make check-sanitizers
```

This rebuilds selected stress binaries with sanitizer instrumentation and runs:

- AddressSanitizer
- UndefinedBehaviorSanitizer

**V7 change:** this gate used to rebuild three binaries (`stress_test`,
`test_torture`, `fuzz_lancius`) against a `liblancius.a` that was **not
instrumented**, so nothing inside the library was ever checked, and 25 of the 28
audits never ran under a sanitizer at all. It now instruments the library and
every audit in the gate and runs all of them under ASan + UBSan +
LeakSanitizer. It still restores a clean non-instrumented build afterwards
(`make -B all`), so a stale sanitized binary can never leak into `make check`.

A standalone UBSan pass runs the checks that only exist outside the combined
mode (signed-integer-overflow, shift, bool, enum, float-cast-overflow,
integer-divide-by-zero, object-size, bounds) with `-fno-sanitize-recover=all`,
so a finding aborts instead of warning:

```bash
make check-ubstrict
```

### Targeted Audits

Transformer validation:

```bash
./audit_transformer_known_answer
```

FP32 validation:

```bash
./audit_fp32_path
```

### Example Runtime Demos

Mute-mathematician micromodel demo (<100M, scores, never speaks):

```bash
./train_micromodel
./eval_verifier
```

Adversarial soak demo:

```bash
./soak_fuzz
```

### Optional ONNX Parity Workflow

Python dependencies are required for the optional ONNX interoperability path:

```bash
python3 -m pip install onnx onnxruntime numpy
```

Example workflow:

```bash
python3 tools/onnx/export_pytorch_onnx.py
python3 tools/audit/audit_pytorch_parity.py
```

> Passing `make check` is the minimum development gate.
> Passing `make check-long` and `make check-sanitizers` is expected before
> release-candidate hardening.

### Gate Integrity Gates

These exist because the gates above were written by the same person who wrote
the code, and a gate nobody checked for its own ability to fail is decoration.

```bash
make check-oracle     # recompute every kernel and graph op in NumPy/PyTorch/closed form
make check-sanitizers # ASan + UBSan + LeakSanitizer over the INSTRUMENTED library and every audit
make check-ubstrict   # UBSan alone with -fno-sanitize-recover=all (signed overflow, shift, casts)
make check-mutation   # inject real defects and require this gate to go red
```

`make check-mutation` is the one that matters most: it makes 20 mutation
attempts (18 real defects + 1 verified-neutral arena-rounding + 2 targets that
cannot be located) and requires the gate to catch every real one. The first run
caught 8 and **missed 7**; each of those 7 became a permanent check in
`audit_v7_hardening`. The current tally is 17 caught, 1 verified behaviourally
neutral, 0 holes, and 2 skipped coverage gaps (`clip_global_norm` and the
`L1→L2` global-norm clip, both recorded in `KNOWN_LIMITATIONS.md`). Details and
the per-mutation record are in `docs/DESPOT_TRUTH_V2.md` §16.

### Cross-Compiler and Cross-Architecture Validation

Every translation unit (`src/` 20, `examples/` 47 = 67 files) is compiled with
the extended strict flag set (`-Wall -Wextra -Wpedantic -Werror`
`-Wcast-align -Wcast-qual -Wwrite-strings -Wformat=2 -Wlogical-op`
`-Wmissing-declarations -Wmissing-prototypes -Wnested-externs`
`-Wold-style-definition -Wpacked -Wpointer-arith -Wredundant-decls -Wshadow`
`-Wstrict-prototypes -Wswitch-default -Wswitch-enum -Wundef -Wunused`
`-Wvarargs`) at both `-O1` and `-O3 -mavx2 -mfma`:

| Compiler | Version | Result |
|---|---|---|
| GCC | 13.3.0 (host) | 67/67 at both `-O1` and `-O3 -mavx2 -mfma` |
| GCC | 14.4.0 (container) | 67/67 at both, full gate suite green |
| GCC | 15.3.0 (container) | 67/67 at both, full gate suite green |
| Clang | 18.1.3 | 67/67 compile-clean against its compatible flag subset¹ |
| aarch64 | `gcc-aarch64-linux-gnu` 14.2.0 | 67/67 compile-clean; 43 binaries cross-built; 7 smoke binaries green under qemu-user |
| x86 ILP32 | GCC 14.4.0 `-m32` | 67/67 compile-clean |

¹ Clang does not accept the GCC-only `-Wlogical-op`, `-Wpacked` or
`-Wredundant-decls`; it was probed with the extracted `libomp` headers.
Clang runtime/link was not exercised on the validation host (no system
`libomp`). ASan-instrumented binaries are not run under qemu-user because ASan's
own initialisation is unsupported there; this is a qemu limitation, not a
Lancius defect.

The external oracles were produced inside the GCC 14 and GCC 15 containers and
compared on the host, so the checking side never links Lancius: 46/46 kernels,
45/45 graph ops, 169/169 train-lib, 11/11 conv2d and 13/13
reductions+softmax.

### Primary-source verification

A finite difference proves the derivative of whatever function you implemented.
It does not prove you implemented the intended function — a wrong constant is
perfectly self-consistent and passes every internal test. So every constant and
equation is also checked against its published source: Hendrycks & Gimpel for
GELU, Ba/Kiros/Hinton for LayerNorm, Zhang & Sennrich for RMSNorm,
Vaswani for the `1/sqrt(d)` scale, Su et al. for RoPE, Loshchilov & Hutter for
AdamW and the cosine schedule, Pascanu et al. for gradient clipping, Ainslie
et al. for GQA grouping, He et al. for init, the TFLite spec for INT8
quantization, IEEE 802.3 for CRC-32, and the datasets' own specifications for
MNIST and CIFAR-10.

That pass found one real error: the GELU comment claimed a max deviation from
erf-exact GELU of `~2e-3`, when the true value is **4.74e-04**. The bound had
never been checked against anything — and the oracle had inherited the same
unverified number. Both are now measured and pinned. The full citation table,
including the one deliberate divergence from the TFLite spec and the claims that
remain unchecked, is `docs/DESPOT_TRUTH_V2.md` §17. Despot V9 (§20) re-proves
every kernel against NumPy 2.5.1 / torch 2.13 CPU; Despot V10 (§21) adds
`make check-physics`, which re-derives the same substrate a second time from
IEEE 754-2019, ISO/IEC 60929 decimal arithmetic, zlib and the source papers —
an engine that never executes Lancius and needs no torch: 284 oracle
comparisons (46/46 kernels + 45/45 graph + 169/169 train-lib + 11/11 conv2d +
13/13 reductions+softmax) plus 56 physics checks, 0 skipped with torch present;
`oracle_gate.sh` fails if torch present but skips>0.

Six gates run on every push (`check`, `check-long`, `check-sanitizers`,
`check-oracle`, `check-physics`, `check-ubstrict`); `check-mutation` runs on
`main` + `workflow_dispatch` (sampled: rebuilds the library per mutation) — see
`.github/workflows/gate.yml`. `check-oracle` requires torch in CI (CPU wheel);
local runs without torch stay green but report loud WARNING skips.
`check-physics` needs only python3's standard library, so it stays green where
torch is absent — but it is then the only gate that can speak about the
numerics substrate at all.
<!-- /SECTION:VALIDATION -->

<!-- SECTION:FEATURE_STATUS -->
## Feature Status

Lancius `V1.2-Stable` is the stable release of the 1.2 cycle. "Stable" here
means the v2 model format and stable C ABI are frozen and the gate suite is
green across the compiler/architecture matrix above; it does not mean every
subsystem below is production-complete. The status column is the honest
per-area state.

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
| Language generation | Experimental | Host-side greedy/temperature/top-k/top-p/min-p sampling with repetition/presence/frequency penalties, streaming, grammar-filtered (constrained) and judge-and-select (best-of-N), beam-search and self-consistency (majority-vote) generation loops, a decode session that introspects a saved 1-token graph and binds per-layer KV caches (attention, GQA, RoPE positions), byte-level, vocab-file and trained-BPE tokenizers, and the `lancius generate` CLI verb (ids or text); `train_generate` and `train_text_lm` train with sparse CE and generate through it. No serving or batched decode |
| Weight interop | Experimental | safetensors read/write (`lancius_safetensors.h`): F64/F32/F16/BF16 and integer/bool tensors convert to FP64, named tensors bind into graph INPUT nodes, hostile headers fail loud; cross-checked against NumPy in `make check` |
| Distributed execution | Experimental | Hand-written TCP ring (`lancius_distributed.h`): all-reduce (sum/max/min), broadcast, barrier; trainer gradient averaging and ZeRO-1 optimizer-state sharding with a parameter gather; loopback-audited with real forked ranks. Data parallel only (no pipeline/tensor parallel), no fault tolerance |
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

> v12R2 targets a mute mathematician (<100M, scores never speaks), not fluency.
<!-- /SECTION:FEATURE_STATUS -->

<!-- SECTION:KNOWN_LIMITATIONS -->
## Known Limitations

Lancius `V1.2-Stable` inherits the v12R2 boundaries; they are intentional and
unchanged by the stable release.

Its limitations are intentional boundaries. They define what this release is
not claiming to be.

> `V1.2-Stable` is a stable release of the runtime, model format and ABI. The
> limitations below define its supported scope.

The binding contract lives in one place: **`KNOWN_LIMITATIONS.md`**. It is
restated here only as essence, so the two can never drift apart:

- Edge/bare-metal inference within documented scope; stable C API covers
  the core inference workflow; v2 binary compatibility guaranteed for
  models written by v11S+; internal APIs may change.
- CPU-only, static graphs, no dynamic shapes; Linux/POSIX is the target
  (verified on x86-64, aarch64 and 32-bit x86; Windows/MSVC is not a target).
  On x86-64 the default build targets AVX2/FMA with no runtime dispatch.
- Transformers, FP32-beyond-matmul, training, and broad ONNX are
  experimental or deferred — each fails loud outside its scope.
- v2 integrity required by default (`checksum == 0` rejected unless
  `LANCIUS_ALLOW_LEGACY_UNVERIFIED=1`).

The `v12R2` scope that this stable release completes is recorded in
`docs/v12R2_SCOPE.md` (historical, completed). The binding boundaries are in
`KNOWN_LIMITATIONS.md`.
<!-- /SECTION:KNOWN_LIMITATIONS -->

<!-- SECTION:MODEL_FORMAT -->
## Model Format

The active model format is **v2** (frozen since v11S; binary compatibility
guaranteed for v2 models written by v11S+; CRC32 integrity required by
default). The contract — magic, versions, flags, loader defenses,
legacy opt-in — is stated once in **`MANIFEST.md`**; the historical
direction note is `docs/v11A1_MODEL_FORMAT.md`.
<!-- /SECTION:MODEL_FORMAT -->

<!-- SECTION:ONNX_INTEROPERABILITY -->
## ONNX Interoperability

Lancius includes an experimental ONNX conversion workflow.

The current path is:

```text
PyTorch / ONNX model
        ↓
ONNX export (static batch)
        ↓
tools/onnx/onnx_to_lancius.py (strict)
        ↓
Lancius binary model
        ↓
Lancius C runtime execution
```

This workflow is intended for validation and interoperability testing.

It is not a general-purpose ONNX runtime.

Support is experimental and strict (violations raise; LeNet-class only;
converter writes v2 models). Operator scope and boundaries are stated once
in **`KNOWN_LIMITATIONS.md`**; the strictness record is `CHANGELOG.md`.

### Optional Python Dependencies

Core Lancius does not require Python.

Python is only needed for ONNX conversion and parity validation:

```bash
python3 -m pip install onnx onnxruntime numpy
```

PyTorch-based workflows additionally require PyTorch and torchvision.

### Example Workflow

Generate a pure ONNX model:

```bash
python3 tools/onnx/build_pure_onnx.py
```

or export a PyTorch LeNet-style model (static batch):

```bash
python3 tools/onnx/export_pytorch_onnx.py
```

Convert the ONNX model to a Lancius binary:

```bash
python3 tools/onnx/onnx_to_lancius.py datasets/samples/pytorch_lenet.onnx datasets/samples/pytorch_lenet.lancius
```

Run parity validation against ONNX Runtime (fails non-zero on divergence):

```bash
python3 tools/audit/audit_pytorch_parity.py
```
<!-- /SECTION:ONNX_INTEROPERABILITY -->

<!-- SECTION:DOCUMENTATION -->
## Documentation

Each document owns one thing; the consolidated map is
[`docs/INDEX.md`](docs/INDEX.md). Start there, then follow pointers:

- `docs/INDEX.md` — **entry point**: every document, its owner, and reading paths
- `STATUS.md` — current release status and the live gate matrix
- `CHANGELOG.md` — per-batch fix history (the only fix list)
- `KNOWN_LIMITATIONS.md` — binding boundaries (the only contract)
- `MANIFEST.md` — compatibility contract (the only compat statement)
- `docs/releases/v12R2/GITHUB_RELEASE_V1.2-Stable.md` — **V1.2-Stable
  release notes** (the canonical stable record)
- `I6_TRAINING_STATUS.md` — historical I6 training record (RC3.x)
- `generation_1/I6/README.md` — I6 model card, architecture, corpus,
  training and evaluation instructions
- `generation_1/I7/README.md` — I7 wide verifier configuration
- `docs/DESPOT_TRUTH_V2.md` — audit proofs incl. V3/V4/V5/V6/V7 addenda
- `docs/ARCHITECTURE.md` — subsystem contracts, invariants, portability
- `docs/HOW_IT_WORKS.md` — honest end-to-end pipeline guide
- `docs/v12R2_SCOPE.md` — completed R2 scope (delivered as V1.2-Stable)
- `docs/releases/v12R1/GITHUB_RELEASE_v12R1.md` — v12R1 release notes
- `docs/releases/v11S/GITHUB_RELEASE_v11S.md` — V1.1-Stable release notes
- `docs/releases/v10S/RELEASE_NOTES_v10S.md` — historical v10S notes
- `docs/releases/v12R2/GITHUB_RELEASE_V1.2-RC3.4.md` — final RC3.x point
  release notes; `GITHUB_RELEASE_V1.2-RC3.3.md`,
  `GITHUB_RELEASE_V1.2-RC3.2.md` and
  `GITHUB_RELEASE_V1.2-RC3.1.md` are the previous points, and
  `GITHUB_RELEASE_V1.2-RC3.md` is the base. Trained models are distributed
  through the GitHub release pages where attached; `*.lancius` is gitignored,
  and generated corpora/checkpoint trees under `generation_1/I7/` are ignored
  in-tree
- `docs/v11A3_SCOPE.md`, `docs/v11A2_SCOPE.md`, `docs/v11A1_SCOPE.md` — frozen history
- `docs/v11A1_MODEL_FORMAT.md`, `docs/v11A1_OPS.md` — historical direction
  (bannered as superseded; do not quote for current behavior)
- `SECURITY.md` — security reporting policy

> Historical files (`v11A*`, `v10S`, RC3.x notes) describe their own
> milestones, not V1.2-Stable. Quoting them for current behavior is a
> documentation bug — report it.
<!-- /SECTION:DOCUMENTATION -->

<!-- SECTION:ROADMAP -->
## Roadmap

Lancius is currently in the v12 development cycle.

The internal milestone progression is:

```text
S → R1 → R2 → R3 → S
```

For public GitHub releases, internal milestones are mapped as follows:

| Internal Milestone | Public Release       | Purpose                              |
|--------------------|----------------------|--------------------------------------|
| `v11A1`            | `V1.1-AlphaRC1`      | Foundation and runtime honesty       |
| `v11A2`            | `V1.1-AlphaRC2`      | Transformer runtime usability        |
| `v11A3`            | `V1.1-AlphaRC3`      | Freeze, hardening, and bug hunting   |
| `v11S`             | `V1.1`               | Stable release                       |
| `v12R1`            | `V1.2RC1`            | Previous development milestone: hardening plus numerical correctness |
| `v12R2`            | `V1.2RC3`            | Base development milestone (R2 phase: mute mathematician learns) |
| `v12R2.1`          | `V1.2RC3.1`          | First point release: model/dataset/fabric iterations; I3 + I4 assets |
| `v12R2.2`          | `V1.2RC3.2`          | Second point release: I6 flagship verifier lands, I5 rules engine |
| `v12R2.3`          | `V1.2-RC3.3`          | Historical point release: corpus label-noise floor removed; prior I6 metric headline withdrawn after audit |
| `v12R2.4`          | `V1.2-RC3.4`          | Final point release: compact I6 family experts, corrected trainer numerics, 150-algorithm expanded stress bundle |
| `v12R2` (1.2.0)    | `V1.2-Stable`         | **Stable release:** consolidates the V1.2-RC3.x line and hardens cross-compiler / cross-architecture builds |
| `v13R1`            | `V1.3-RC1` (dev line) | **Next development milestone:** Lancius Generation 2 Models — new model line, same gate discipline |

### Current Milestone

This release is:

```text
V1.2-Stable  (internal line v12R2, version v1.2.0)
```

Its theme is:

> Mute mathematician learns, and the tree is proven portable. V1.2-Stable
> consolidates v12R1 honesty, corrected training numerics, the compact I6
> verifier family and the I7 configuration, and validates the C sources across
> GCC 13/14/15, Clang 18, aarch64 and 32-bit x86. I6 scores generated
> checker-derived verdict features; it does not parse or solve free-form math.

Stable baseline: V1.1-Stable. Previous development milestone: v12R1.

### Next Milestone

The next development milestone is `v13R1`, dedicated to **Lancius Generation 2 Models**.
It opens the v13 series after V1.2-Stable; scope is fixed in
`docs/v13R1_SCOPE.md`. Generation 2 Models is a new model line trained and
evaluated under the same gate discipline as the v12 cycle.

### Stable Release

`V1.2-Stable` **is** the stable release of the 1.2 cycle. It supersedes
`V1.1-Stable` while keeping the v2 model format and stable C ABI compatible.
The next stable release will be `v13S` (public `V1.3`), cut after the v13
cycle completes its hardening gate.
<!-- /SECTION:ROADMAP -->

<!-- SECTION:SECURITY -->
## Security

Lancius `v12R2` is a development milestone, not a hardened release.
Report issues privately before public disclosure; treat untrusted model
files as untrusted input (CRC is integrity, not trust). The policy lives
in **`SECURITY.md`** — stated there, not repeated here. The current release
is `V1.2-Stable`; development continues on `v13R1` (Generation 2 Models).
<!-- /SECTION:SECURITY -->

<!-- SECTION:LICENSE -->
## License

Lancius is free software.

This project is licensed under the **GNU General Public License v3.0**.

SPDX-License-Identifier: `GPL-3.0-or-later`

This program is free software: you can redistribute it and/or modify it
under the terms of the GNU General Public License as published by the Free
Software Foundation, either version 3 of the License, or, at your option,
any later version.

This program is distributed in the hope that it will be useful, but WITHOUT
ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for
more details.

You should have received a copy of the GNU General Public License along with
this program. If not, see:

<https://www.gnu.org/licenses/gpl-3.0.html>

### Source Availability

Under GPLv3, if you distribute binaries built from this project, you must
also provide recipients with access to the complete corresponding source
code under the same license terms.

For this repository, the corresponding source code is the complete contents
of the source tree used to build the distributed binaries.
<!-- /SECTION:LICENSE -->

<!-- README_END -->
