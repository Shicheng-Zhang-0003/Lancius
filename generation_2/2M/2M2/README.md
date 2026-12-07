# 2M2 — Qwen-as-CU / Lancius-as-ALU CPU (C Implementation)

**2M2 is a superset of 2M1**: the same 64 cloned Lancius I7 verifiers
(8 families × 8 clones, 5.2G) are reorganized as the ALU array of a
von Neumann-style CPU. Qwen2.5-3B is the Control Unit (CU). All CPU
orchestration is written in C; the only Python left is the Qwen planner
bridge, because Qwen itself is loaded through `transformers`.

## Architecture

```
                       ┌──────────────────────────────┐
                       │  Qwen2.5-3B — Control Unit   │
                       │  (one-shot planner, Python)  │
                       └──────────────┬───────────────┘
                                      │ emits 2M2 assembly
                                      ▼
┌─────────────────────────────────────────────────────────────┐
│                  C CPU core (fast path)                     │
│                                                             │
│   FETCH ──► DECODE ──► EXECUTE ──► WRITEBACK                 │
│     │          │           │            │                   │
│     │          │           ├── VERIFY   │  flags: Z N P V    │
│     │          │           ├── VERIFY8  │                   │
│     │          │           ├── VERIFYALL│  (8-clone median)  │
│     │          │           └── BRANCH   │                   │
│     ▼          ▼                        ▼                   │
│  L1/L2 cache (full 128×65 f64 lines), register file R0-R7   │
└─────────────────────────────────────────────────────────────┘
                                      │
                       ┌──────────────▼───────────────┐
                       │  64 Lancius ALUs (8 × 8)     │
                       │  .lancius via liblancius.a   │
                       └──────────────────────────────┘
```

### Why Qwen is a planner, not a per-instruction decoder

A 3B model on CPU needs ~3 s of compute per plan even when resident, while
the C CPU executes an instruction in microseconds. Calling Qwen before every
instruction would make the CPU thousands of times slower than the ALUs.
Instead the CU works like a microprogrammed control store:

1. Qwen receives the problem (and optional candidate answer) **once**.
2. It chooses up to three ALU families, best first, and emits an ISA program.
3. The C FDE loop executes that program at full speed, including conditional
   fallback to the next family when the verdict is not positive.

The planner runs one-shot by default. For repeated problems, start
`qwen_cu.py --serve` once and pass `--qwen-socket`: the model stays resident
and the fixed system prompt is prefilled once, so each additional plan costs
~3 s instead of ~10 s.

The experimental `--qwen-decide` flag keeps the old per-instruction popen path
for comparison, but the default Qwen mode is the planner.

## Components

| Component | Implementation |
|---|---|
| **CU (Control Unit)** | Qwen2.5-3B planner (`scripts/qwen_cu.py`) or deterministic decode |
| **ALU** | 64 Lancius I7 `.lancius` models (8 families × 8 clones) |
| **Register File** | R0–R7 (65-dim f64 × 128 batch), PC, IR, FLAGS |
| **L1 Cache** | 16 lines, fully associative |
| **L2 Cache** | 64 lines, direct-mapped |
| **Data Bus** | Bidirectional: feature vectors, verdicts |
| **Address Bus** | Unidirectional: CU → memory/cache |
| **Control Bus** | Unidirectional: CU → ALU select, clock enable |

## ISA

| Opcode | Operands | Description |
|---|---|---|
| `LOAD` | `reg, addr` | Load a 128×65 feature batch from memory/cache |
| `STORE` | `reg, addr` | Store a register batch to memory/cache |
| `VERIFY` | `reg, family` | Run the family's clone 1 ALU |
| `VERIFY8` | `reg, clone` | Run a specific clone (1–8) of the selected family |
| `VERIFYALL` | `reg, family` | Run all 8 clones, set flags from the median verdict |
| `BRANCH` | `cond, addr` | Conditional jump; `cond` is a flag bitmask |
| `JMP` | `addr` | Unconditional jump |
| `HALT` | — | Stop execution |
| `NOP` | — | No operation |

Branch/jump targets may be numeric (`5`, `0x20`) or labels (`done:`).
Comments start with `;` or `#`.

**Flag bits:** Z=0x01 (undecidable), N=0x02 (invalid), P=0x04 (valid),
V=0x08 (verdict valid), C=0x10 (carry/overflow), I=0x20 (interrupt enable).

`VERIFY` sets flags from the verdict: `|v| < 0.2` → Z, `v < 0` → N, otherwise P;
V is always set. A typical fallback chain is `BRANCH 0x04, done` (stop on a
positive verdict).

## Build

Build the Lancius runtime first (the 2M2 binary links `build/lib/liblancius.a`
for in-process ALU execution), then build 2M2:

```bash
make -j"$(nproc)"     # from the repository root
cd generation_2/2M/2M2
make                  # -O2 -Wall -Wextra -Wpedantic -Werror -std=c11
make test             # builds and runs the full test suite
```

## Run

All commands are run from the repository root (the binary uses relative
paths for the models and the Lancius CLI).

```bash
# Built-in demo programs
generation_2/2M/2M2/bin/cpu --program 0 --max-cycles 50

# Assembly program with labels
generation_2/2M/2M2/bin/cpu --asm-file generation_2/2M/2M2/programs/math_verify.asm

# Real 2M1 feature vector (65 f64 or a full 128x65 f64 batch)
generation_2/2M/2M2/bin/cpu --asm-file generation_2/2M/2M2/programs/test_program.asm \
    --feature-file /path/to/vector.bin

# Qwen CU: plan once, execute in C
generation_2/2M/2M2/bin/cpu --load-qwen \
    --problem "Solve for x: 2x + 3 = 7" --candidate "x = 2" \
    --feature-file /path/to/vector.bin

# Resident planner: load Qwen once, serve many plans over a Unix socket
python3 generation_2/2M/2M2/scripts/qwen_cu.py --serve \
    --socket /tmp/2m2_qwen.sock &
generation_2/2M/2M2/bin/cpu --load-qwen \
    --problem "Solve for x: 2x + 3 = 7" --candidate "x = 2" \
    --qwen-socket /tmp/2m2_qwen.sock --feature-file /path/to/vector.bin

# Ensemble: all 8 clones per family (median verdict; 8 model loads on first use)
generation_2/2M/2M2/bin/cpu --load-qwen --ensemble \
    --problem "Solve for x: 2x + 3 = 7" --feature-file /path/to/vector.bin

# Fallback: run each ALU through the `lancius run` subprocess instead
generation_2/2M/2M2/bin/cpu --program 0 --alu-cli

# Debug: keep the native 128-row verifier batch
generation_2/2M/2M2/bin/cpu --program 0 --full-batch

# Reuse a previously generated plan
generation_2/2M/2M2/bin/cpu --load-qwen --plan-file plan.asm

# Test the planner without loading Qwen
python3 generation_2/2M/2M2/scripts/qwen_cu.py --dry-run \
    --problem "Solve for x: 2x + 3 = 7"
```

## Solve mode: Qwen solves + revises, Lancius verifies

`solve.py` is the end-to-end bridge that turns the C CPU + Lancius ALUs into a
self-checking problem solver. Qwen (the CU) generates an answer, picks the
verifier families, and revises on negative verdicts — everything except Qwen's
text generation and I7 feature extraction runs in C:

```bash
# Built-in calibrated demo set (linear solve, quadratic, calculus,
# number theory, linear algebra, modular arithmetic, basic arithmetic)
python3 generation_2/2M/2M2/solve.py

# A single natural-language question (auto-mapped to KNOWN_PROBLEMS)
python3 generation_2/2M/2M2/solve.py \
    --problem "Solve for x: 2x + 3 = 7" \
    --max-iters 3 --max-new-tokens 128 --dtype float32

# A basic arithmetic question (now calibrated: 2 + 2 -> arithmetic)
python3 generation_2/2M/2M2/solve.py \
    --problem "What is 2 + 2?" \
    --max-iters 3 --max-new-tokens 96 --dtype float32

# Force a specific calibrated KNOWN_PROBLEMS key
python3 generation_2/2M/2M2/solve.py \
    --problem "Solve x^2 + 5x + 6 = 0" --canonical "x^2 - 5x + 6 = 0"
```

Solve-mode flow (per problem):

1. **Qwen solves** the problem (`Final answer: ...`).
2. **CU plans**: Qwen picks up to 3 verifier families, best first. A calibrated
   problem's home family (from `ALGO_FAMILY`) is always appended as a fallback.
3. **Feature extraction** (`generation_2/2M/2M1/feature_extractor.py`) turns the
   (problem, candidate) into a real 65-dim I7 feature vector using `check()` /
   `row_features_i6()`, pinned z-score + clamp at 8.
4. **The C CPU** runs `VERIFYALL R0, <family>` → the 8-clone ensemble median
   verdict, returned in microseconds.
5. **Revise**: if the median verdict is below `+0.8`, the verdict is fed back
   to Qwen as correction feedback and Qwen re-solves. Up to `MAX_ITERS` rounds.
6. **Accept** when any family returns `>= +0.8`; otherwise report the best
   verdict.

Uncalibrated questions (no `KNOWN_PROBLEMS` match) emit a warning: feature
params fall back to seeded-random values, so verdicts are unreliable. For such
problems the loop still runs end-to-end, but a negative verdict does **not**
block acceptance — Qwen's answer is accepted and the verdict is reported for
transparency only (verdicts are meaningless without calibrated params).

### Measured solve-mode results (float32, resident prefix cache)

| Problem | Qwen answer | Plan | Verdict | Accepted | Time |
|---|---|---|---|---|---|
| `2x + 3 = 7` | `x = 2` | algebra | `+1.000` | yes | ~7 s |
| `x^2 - 5x + 6 = 0` | `x = 2, 3` | algebra | `+1.000` | yes | ~8 s |
| derivative of `x^3` | `3x^2` | calculus | `+1.000` | yes | ~8 s |
| `gcd(48, 18)` | `gcd(48, 18) = 6` | number_theory | `+1.000` | yes | ~9 s |
| `det([[1,2],[3,4]])` | `-2` | linear_algebra | `+1.000` | yes | ~23 s |
| `2^4 mod 7` | `2` | number_theory | `+1.000` | yes | ~20 s |
| `2 + 2` | `4` | algebra | `+1.000` | yes | ~6 s |

A revision case (wrong answer fed back to Qwen):

- Qwen answers `x = 5` to `2x + 3 = 7` → algebra verdict `-0.000`.
- Feedback `("The answer is probably wrong...")` → Qwen revises to `x = 2` → verdict `+1.000`.

Per-iteration cost is dominated by Qwen generation (~3 s per answer) plus one
`VERIFYALL` (~48 ms warm, ~200 ms on first family load). Uncalibrated
problems skip calibration and fall back to seeded-random params, so their
verdicts are unreliable; such problems are accepted with a warning rather than
rejected on a meaningless verdict.

### Feature vectors

`generation_2/2M/2M1/feature_extractor.py` writes either 65 f64 values or a
pre-tiled 128×65 batch (`save_vector`). Both are accepted. Features are
already normalized (pinned z-score, clamp at 8) by the extractor; the CPU
loads them unchanged.

### Producing a feature vector

```bash
python3 - <<'EOF'
import sys
sys.path.insert(0, 'generation_2/2M/2M1')
from feature_extractor import extract_features, save_vector

vec = extract_features(
    'Solve for x: 2x + 3 = 7',
    'x = 2',
    'algebra',
    algo_name='linear_solve',
    params={'a': 2, 'b': 3, 'x': 2, 'c': 7},
)
save_vector(vec, '/tmp/vector.bin')
EOF
```

## Performance

Measured on the current machine:

| Operation | Time |
|---|---|
| C FDE cycle (LOAD/BRANCH/HALT) | microseconds |
| One ALU `VERIFY`, warm (in-process, single-row) | ~6 ms |
| One ALU `VERIFY`, first use (includes 83 MB model load) | ~200 ms |
| One ALU `VERIFY`, full 128-row batch (in-process) | ~160 ms |
| One ALU `VERIFY` via `lancius run` subprocess (`--alu-cli`) | ~350 ms |
| `VERIFYALL` (8 clones, warm) | ~48 ms |
| `VERIFYALL` end-to-end (includes 8 model loads) | ~1.6 s |
| Qwen planner, one-shot (float32, includes load) | ~10 s |
| Qwen planner, resident server (per plan) | ~2.8 s |
| End-to-end Qwen plan + algebra verify (resident) | ~3.1 s |
| End-to-end Qwen plan + 8-clone ensemble (resident) | ~4.5 s |

The default path loads each verifier once through `liblancius.a` and executes
it in-process. Because all 128 rows of a verifier's feature batch are
identical and only row 0's logits are read, the loader shrinks the batch to a
single row before scheduling (`--full-batch` disables this). That cuts warm
ALU inference ~26× versus the native batch and ~59× versus subprocess
execution. Model load, not inference, now dominates the first call;
`--alu-cli` keeps the old `lancius run` path as a fallback.

The planner defaults to float32 because the teacher checkpoint is bf16 and
this CPU has no native BF16 kernels; `--dtype auto` keeps the smaller bf16
weights but is ~2× slower in generation. The resident server also prefills
the fixed system prompt once and reuses its KV cache, so each plan only
prefills the short user text. A resident server holds ~12 GB of model memory,
so use `--dtype auto` on memory-constrained machines.

## Tests

`tests/run_tests.sh` covers:

- built-in program execution and halt
- label assembly and conditional branching
- multi-family fallback (`math_verify.asm`)
- 4-family fallback chain (`multi_family_chain.asm`)
- `VERIFYALL` 8-clone ensemble (`ensemble.asm`)
- single-row vs full-batch verdict equivalence
- `--alu-cli` subprocess fallback
- Qwen planner output (dry-run, no model load)
- resident planner Unix-socket protocol (dry-run server)
- planner `--ensemble` mode

```bash
cd generation_2/2M/2M2 && make test
```

## Files

```
generation_2/2M/2M2/
├── include/
│   ├── isa.h              # Opcodes, registers, flags, families
│   ├── registers.h        # Register file
│   ├── cache.h            # L1/L2 cache hierarchy
│   ├── bus.h              # Data/address/control buses
│   ├── alu_interface.h    # 64-ALU wrapper
│   ├── control_unit.h     # CU interface
│   └── cpu.h              # CPU state and FDE cycle
├── src/
│   ├── isa.c              # Assembler/encoder/decoder
│   ├── registers.c        # Register file
│   ├── cache.c            # Cache implementation
│   ├── bus.c              # Bus implementation
│   ├── alu_interface.c    # in-process liblancius ALUs + CLI fallback
│   ├── control_unit.c     # CU decide/interpret (Qwen popen + deterministic)
│   ├── cpu.c              # FDE cycle, execute, writeback
│   └── main.c             # CLI, assembly loader, feature loader
├── programs/
│   ├── test_program.asm
│   ├── math_verify.asm
│   ├── multi_family_chain.asm
│   └── ensemble.asm
├── scripts/
│   ├── qwen_cu.py         # Qwen CU planner (one-shot + resident server)
│   └── solve.py           # Qwen solve + revise bridge (C CPU verifies)
├── tests/
│   └── run_tests.sh
├── Makefile
└── README.md
```

## Prerequisites

- `generation_2/2M/2M1/models/` with the 64 cloned I7 models (gitignored)
- `generation_2/2M/2M1/teacher/` with Qwen2.5-3B weights (gitignored, only for `--load-qwen`)
- Lancius built at `build/bin/lancius` (only needed with `--alu-cli`)
- gcc, Python 3 + transformers/torch for the Qwen planner
- ~12 GB free RAM if the planner runs in the default float32 dtype

## Relation to 2M1 and 2M3

- **2M1** was the flat verify-revise loop (Python): Qwen generates an answer,
  the 64 verifiers score it.
- **2M2** wraps the same verifiers in a CPU abstraction: control flow,
  registers, caches, ensembling, and conditional fallback between families.
- **2M3+** will add the 3D fluid-layer / memory-layout-translation idea across
  families; 2M2 deliberately keeps the families independent.
