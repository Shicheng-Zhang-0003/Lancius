# Lancius V1.2-Stable

| Field | Value |
|---|---|
| Public tag | `V1.2-Stable` |
| Internal line | `v12R2` (V1.2 cycle) |
| Release date | 2026-12-02 |
| Type | Stable release: consolidates the V1.2-RC3.x line and hardens the C tree for cross-compiler and cross-architecture builds |
| Compatibility | No v2 model-format or stable-C-ABI break since V1.1-Stable. Retrained weights from the RC3.x line load unchanged. |
| License | GPL-3.0-or-later |

## Overview

Lancius V1.2-Stable is the stable release of the 1.2 cycle. It ships the
runtime, compiler, trainers, model cards and audit suite that the V1.2-RC3.x
line developed, with the tree validated across three GCC major versions, a
second compiler family, and two additional target profiles (64-bit ARM and
32-bit x86).

Nothing in this release changes the v2 model format, the stable C ABI, or the
numerical definitions of the kernels. The release work was portability and
documentation: every C translation unit in `src/` and `examples/` now compiles
cleanly under an extended strict-warning set with `-Werror` on GCC 13, 14 and
15; the same sources build and run on aarch64; and the build systems no longer
assume an x86-64 host.

## What is in the stable release

- **Runtime and compiler.** Static graph execution, linear-scan memory
  planning, the v2 serialized model format (CRC32 body integrity), the stable
  C API (opaque handles + thread-local errors), quantisation, sandbox and
  training library.
- **Transformer inference.** KV-cache prefill/generation, Flash Attention,
  RoPE, GQA, SwiGLU, RMSNorm and LayerNorm, covered by the known-answer and
  oracle gates.
- **Trainers and verifiers.** The unified trainer, the I6 compact four-family
  verifier line (RC3.4), and the I7 wide verifier configuration. Model cards
  and reproduction commands live under `generation_1/`.
- **Audit suite.** External NumPy/PyTorch oracles, a mutation gate, ASan/UBSan
  and strict-UBSan gates, a physics oracle, and the V7 hardening audit.

The RC3.3 I6 headline remains withdrawn. RC3.4 metrics are the current,
independently computed continuous-MAE/MSE results; see
`generation_1/I6/README.md` for scope. Those verifiers classify
checker-derived features and do not parse free-form math questions.

## Cross-compiler and cross-architecture hardening

This is the headline work of the stable release.

### Compilers

Every file in `src/` (20 units) and `examples/` (47 units) was compiled with:

```text
-Wall -Wextra -Wpedantic -Werror -Wcast-align -Wcast-qual -Wwrite-strings
-Wformat=2 -Wlogical-op -Wmissing-declarations -Wmissing-prototypes
-Wnested-externs -Wold-style-definition -Wpacked -Wpointer-arith
-Wredundant-decls -Wshadow -Wstrict-prototypes -Wswitch-default
-Wswitch-enum -Wundef -Wunused -Wvarargs -std=c11 -I./include -fPIC -fopenmp
```

at both `-O1` and the production `-O3 -mavx2 -mfma`, with zero warnings.

| Compiler | Version | `-O1` | `-O3 -mavx2 -mfma` |
|---|---|---:|---:|
| GCC | 13.3.0 | 67/67 | 67/67 |
| GCC | 14.4.0 | 67/67 | 67/67 |
| GCC | 15.3.0 | 67/67 | 67/67 |
| Clang | 18.1.3 | 67/67 | compile-only probe¹ |

¹ Clang was probed with its compatible subset of the flags (Clang does not
accept GCC-only `-Wlogical-op`, `-Wpacked` or `-Wredundant-decls`) against the
extracted `libomp` headers. Clang runtime/link was not exercised because the
validation host has no system `libomp`.

### Architectures and data models

| Target | Toolchain | Result |
|---|---|---|
| x86-64 (LP64) | GCC 13/14/15 | Full gate suite green |
| aarch64 (LP64) | `gcc-aarch64-linux-gnu` 14.2.0 | 43 binaries cross-built; 7 smoke binaries ran clean under qemu-user |
| x86 (ILP32) | GCC 14.4.0 with `-m32` | 67/67 compile-clean at the strict flag set |

The aarch64 run exercised `audit_v7_hardening` (346 checks), `audit_ffi`,
`audit_internals`, `audit_fp32_path`, `audit_memory_pool`,
`test_grad_check` and a non-ASan build of `test_diamond_memory`, all exit 0.
ASan-instrumented binaries are not run under qemu-user (ASan's own
initialisation is unsupported there); this is a qemu limitation, not a Lancius
defect.

### Portability defects fixed

All fixes are behaviour-neutral on x86-64 LP64:

- Runtime pool and flat-buffer offset casts route through `(uintptr_t)` so
  Clang's `-Wcast-align` does not flag `uint8_t *` → `double *` / `float *`.
- `_POSIX_C_SOURCE 200809L` is declared where `clock_gettime` / `CLOCK_*` are
  used; GCC's `-fopenmp` happened to define `_REENTRANT`, Clang's does not.
- The autodiff capacity guard no longer wraps on ILP32
  (`(size_t)UINT32_MAX + 1 == 0` made the old check always true).
- `uint64_t` handles print through `PRIu64`, so `%lu` no longer mismatches
  `unsigned long long` on 32-bit.
- Dead locals removed and missing final newlines added.
- `v2_header` is pinned with `_Static_assert`s on size and field offsets.
- The makefile derives `-mavx2 -mfma` from the compiler target
  (`$(CC) -dumpmachine`), not from the host, so `make
  CC=aarch64-linux-gnu-gcc` cross-builds. CMake already gated the flags on
  `CMAKE_SYSTEM_PROCESSOR`.

## Validation

The release was gated on the host GCC 13 toolchain and re-run inside official
`gcc:14` and `gcc:15` containers. Every gate below passed on GCC 13, 14 and 15:

| Gate | Result |
|---|---|
| `make check` | Green |
| `make check-long` | Green |
| `make check-sanitizers` | Green |
| `make check-ubstrict` | 29 clean, 0 findings |
| `make check-physics` | 56 checks, 0 failures |
| `make check-mutation` | 17 caught, 0 survived, 2 skipped² |
| External oracle | 46/46 kernels, 45/45 graph, 169/169 train-lib, 11/11 conv, 13/13 math |
| CMake (static + shared) | `liblancius.a` + `liblancius.so` built under GCC 14 and 15 |

² The two skips (`clip_global_norm`, `global-norm clip L1→L2`) are the known
mutation-target coverage gap recorded in `KNOWN_LIMITATIONS.md`; they are not
gate failures.

The external oracle is independent: the C probes only dump numbers, and the
comparisons are computed by NumPy, PyTorch autograd and closed forms on the
host. Dumps were produced inside each compiler container and compared on the
host, so the oracle does not link or import Lancius on the checking side.

## Building

### Make

```bash
make -j"$(nproc)"
make check
```

Outputs land under `build/`: `build/lib/liblancius.a`, `build/bin/`, and
`build/obj/`.

Cross-build example:

```bash
make CC=aarch64-linux-gnu-gcc -j"$(nproc)"
```

### CMake

```bash
cmake -S . -B build-cmake -DCMAKE_BUILD_TYPE=Release
cmake --build build-cmake -j"$(nproc)"
```

A cross build needs a CMake toolchain file so `CMAKE_SYSTEM_PROCESSOR`
reflects the target.

### Requirements

- C11 compiler with OpenMP (GCC or Clang; OpenMP is a hard dependency)
- GNU Make, or CMake 3.15+
- Linux/POSIX (pthreads and `unistd.h` are used; Windows/MSVC is not a target)
- Python 3 + NumPy for `make check-oracle`; PyTorch CPU for the full oracle
  evidence

On x86-64 the default build enables `-mavx2 -mfma`; the resulting binary
requires an AVX2-capable CPU. There is no runtime CPU dispatch. To target
baseline x86-64, remove those two flags.

## Compatibility

- **Model format:** v2, frozen since V1.1-Stable, with CRC32 body integrity.
  Models written by V1.1-Stable and every V1.2-RC3.x point load unchanged.
- **Stable C ABI:** unchanged from V1.1-Stable. The stable-API symbol set is
  checked by `tools/audit/audit_abi.py`.
- **Numerics:** kernel definitions are unchanged in this release. The
  portability fixes above do not alter results on supported 64-bit targets.
- **I6 models:** the RC3.4 feature contract and train-only normaliser remain
  the contract for those weights; do not reuse RC3.3 scalers.

## Known limitations

See `KNOWN_LIMITATIONS.md` for the binding list. For this release the relevant
boundaries are:

- OpenMP is required at build time; the tree uses bare `#pragma omp` in
  several units.
- Linux/POSIX only.
- No runtime CPU dispatch; `-mavx2` targets AVX2 hardware.
- Big-endian targets are not runtime-tested. The serializer writes an
  explicit little-endian layout field by field, so the format is
  endian-normalised by construction.
- Clang is compile-clean but was not link/run-tested on the validation host.
- GPU, dynamic shapes and distributed execution remain out of scope.

## Documentation

The consolidated index is `docs/INDEX.md`. The current status is
`STATUS.md`; the fix history is `CHANGELOG.md`; the compatibility contract is
`MANIFEST.md`; the boundaries are `KNOWN_LIMITATIONS.md`.
