# Build and validation

How to build the tree and how to prove it (the full gate battery).

> Part of the V1.3-RC1 documentation set. The hub is the repository [README](../../README.md);
> the binding contract remains [KNOWN_LIMITATIONS.md](../../KNOWN_LIMITATIONS.md).

## Building

Lancius is primarily built with GNU Make.

### Requirements

- C11-compatible compiler with OpenMP: GCC (13, 14, 15 tested) or Clang
  (18 compile-clean). OpenMP is a hard build dependency.
- GNU Make, or CMake 3.15+
- Linux/POSIX (`pthread.h` and `unistd.h` are used; Windows/MSVC is not a
  target)
- Python3 + NumPy for `make check-oracle` (hard requirement: `kernel_oracle.py`/`graph_oracle.py` import NumPy at module scope); PyTorch CPU for the full oracle evidence — 306 comparisons on the 2026-12-23 post-RC1 tree (290 on the V1.3-RC1 tree) (`pip install --index-url https://download.pytorch.org/whl/cpu torch`; conv/math/trainlib layers have no non-circular NumPy fallback)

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

## Validation

Lancius `V1.3-RC1` uses a layered validation suite, inherited from the
V1.2-Stable battery and extended with the training-framework audits (creation
ops, the reference trainers, distributed, dynamic shapes, layers, profiler,
metrics). The stable baseline was gated on GCC 13 and re-run inside official
GCC 14 and GCC 15 containers, plus real aarch64 and ILP32 (`-m32`) builds.
Every gate below passed on GCC 13, 14 and 15.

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
- V1.3-RC1 training-framework audits: creation ops (`audit_creation_ops`,
  1111 checks incl. op-registry/serialization walks), the training framework
  (94 checks incl. gradchecks), train backward incl. higher-order, per-sample
  gradients and hooks (62), dynamic shapes incl. symbolic dims and packing
  (117), distributed collectives/DP/ZeRO-1/tensor-parallel (31), layers,
  profiler/anomaly, metrics/TensorBoard events, mixed precision and
  checkpointing; plus the reference trainers with convergence gates —
  `train_generate`, `train_text_lm`, `train_create_judge`, `train_grpo`,
  `train_dpo`, `train_ppo`; plus the exact-structure framework gate
  `audit_exact_train` (193 checks) and its trainer `train_exact6`. The tallies are in the
  [release notes](../releases/v13R1/GITHUB_RELEASE_V1.3-RC1.md).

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
the code; a gate whose ability to fail has never been demonstrated adds no
evidence.

```bash
make check-oracle     # recompute every kernel and graph op in NumPy/PyTorch/closed form
make check-sanitizers # ASan + UBSan + LeakSanitizer over the INSTRUMENTED library and every audit
make check-ubstrict   # UBSan alone with -fno-sanitize-recover=all (signed overflow, shift, casts)
make check-mutation   # inject real defects and require this gate to go red
```

`make check-mutation` is the one that matters most: it injects real defects
and requires the gate to catch them. The first run caught 8 and **missed 7**;
each of those 7 became a permanent check in `audit_v7_hardening`. The latest
recorded run (the V1.3-RC1 release notes) made 20 attempts: 15 caught,
0 survived, 1 verified behaviourally neutral, and 4 skipped pre-existing
coverage gaps — tallies move with the tree as targets do. On 2026-12-23 the
four stale targets were repaired and the run made 20 attempts: **19 caught,
0 survived, 1 verified behaviourally neutral, 0 skipped**. The per-mutation
record is in `docs/DESPOT_TRUTH_V2.md` §16/§20.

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
compared on the host, so the checking side never links Lancius. The current
oracle tally on the 2026-12-23 post-RC1 tree is 306 comparisons: 52/52
kernels, 45/45 graph ops, 185/185 train-lib (including the RL losses and the
log-softmax KL rows), 11/11 conv2d and 13/13 reductions+softmax (V1.3-RC1
recorded 290: 169 train-lib; the V1.2-Stable matrix recorded 46/46 kernels).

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
an engine that never executes Lancius and needs no torch: 306 oracle
comparisons (52/52 kernels + 45/45 graph + 185/185 train-lib + 11/11 conv2d +
13/13 reductions+softmax) plus 56 physics checks and the 1314-check
`make check-2mc` series gate (1201 2MC contract + 113 2MC5 language/4
checkers/splits/policy5/transformer/library/round-trip checks), 0 skipped
with torch present;
`oracle_gate.sh` fails if torch present but skips>0.

Seven gates run on every push (`check`, `check-long`, `check-sanitizers`,
`check-oracle`, `check-2mc`, `check-physics`, `check-ubstrict`);
`check-mutation` runs on `main` + `workflow_dispatch` (sampled: rebuilds the
library per mutation) — see `.github/workflows/gate.yml`. `check-oracle` requires torch in CI (CPU wheel);
local runs without torch stay green but report loud WARNING skips.
`check-physics` needs only python3's standard library, so it stays green where
torch is absent — but it is then the only gate that exercises the
numerics substrate at all.

