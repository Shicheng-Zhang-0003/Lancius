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
                       │  .lancius via `lancius run`  │
                       └──────────────────────────────┘
```

### Why Qwen is a planner, not a per-instruction decoder

A 3B model on CPU needs ~13 s per invocation (mostly weight loading), while
the C CPU executes an instruction in microseconds. Calling Qwen before every
instruction would make the CPU thousands of times slower than the ALUs.
Instead the CU works like a microprogrammed control store:

1. Qwen receives the problem (and optional candidate answer) **once**.
2. It chooses up to three ALU families, best first, and emits an ISA program.
3. The C FDE loop executes that program at full speed, including conditional
   fallback to the next family when the verdict is not positive.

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

```bash
cd generation_2/2M2
make                  # -O2 -Wall -Wextra -Wpedantic -Werror -std=c11
make test             # builds and runs the full test suite
```

## Run

All commands are run from the repository root (the binary uses relative
paths for the models and the Lancius CLI).

```bash
# Built-in demo programs
generation_2/2M2/bin/cpu --program 0 --max-cycles 50

# Assembly program with labels
generation_2/2M2/bin/cpu --asm-file generation_2/2M2/programs/math_verify.asm

# Real 2M1 feature vector (65 f64 or a full 128x65 f64 batch)
generation_2/2M2/bin/cpu --asm-file generation_2/2M2/programs/test_program.asm \
    --feature-file /path/to/vector.bin

# Qwen CU: plan once, execute in C
generation_2/2M2/bin/cpu --load-qwen \
    --problem "Solve for x: 2x + 3 = 7" --candidate "x = 2" \
    --feature-file /path/to/vector.bin

# Ensemble: all 8 clones per family (median verdict, ~3 s per VERIFYALL)
generation_2/2M2/bin/cpu --load-qwen --ensemble \
    --problem "Solve for x: 2x + 3 = 7" --feature-file /path/to/vector.bin

# Reuse a previously generated plan
generation_2/2M2/bin/cpu --load-qwen --plan-file plan.asm

# Test the planner without loading Qwen
python3 generation_2/2M2/scripts/qwen_cu.py --dry-run \
    --problem "Solve for x: 2x + 3 = 7"
```

### Feature vectors

`generation_2/2M1/feature_extractor.py` writes either 65 f64 values or a
pre-tiled 128×65 batch (`save_vector`). Both are accepted. Features are
already normalized (pinned z-score, clamp at 8) by the extractor; the CPU
loads them unchanged.

### Producing a feature vector

```bash
python3 - <<'EOF'
import sys
sys.path.insert(0, 'generation_2/2M1')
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
| One Lancius ALU call (`VERIFY`) | ~360–390 ms |
| `VERIFYALL` (8 clones) | ~3.1 s |
| Qwen planner (3B, CPU, one JSON decision) | ~13 s |
| End-to-end Qwen plan + algebra verify | ~13.4 s |

Subprocess overhead dominates each ALU call; the C orchestration itself is
negligible. This is the main throughput limit of 2M2 and the motivation for
the next generation.

## Tests

`tests/run_tests.sh` covers:

- built-in program execution and halt
- label assembly and conditional branching
- multi-family fallback (`math_verify.asm`)
- 4-family fallback chain (`multi_family_chain.asm`)
- `VERIFYALL` 8-clone ensemble (`ensemble.asm`)
- Qwen planner output (dry-run, no model load)
- planner `--ensemble` mode

```bash
cd generation_2/2M2 && make test
```

## Files

```
generation_2/2M2/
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
│   ├── alu_interface.c    # popen → lancius run, verdict parsing
│   ├── control_unit.c     # CU decide/interpret (Qwen popen + deterministic)
│   ├── cpu.c              # FDE cycle, execute, writeback
│   └── main.c             # CLI, assembly loader, feature loader
├── programs/
│   ├── test_program.asm
│   ├── math_verify.asm
│   ├── multi_family_chain.asm
│   └── ensemble.asm
├── scripts/
│   └── qwen_cu.py         # Qwen CU planner (emits 2M2 assembly)
├── tests/
│   └── run_tests.sh
├── Makefile
└── README.md
```

## Prerequisites

- `generation_2/2M1/models/` with the 64 cloned I7 models (gitignored)
- `generation_2/2M1/teacher/` with Qwen2.5-3B weights (gitignored, only for `--load-qwen`)
- Lancius built at `build/bin/lancius`
- gcc, Python 3 + transformers/torch for the Qwen planner

## Relation to 2M1 and 2M3

- **2M1** was the flat verify-revise loop (Python): Qwen generates an answer,
  the 64 verifiers score it.
- **2M2** wraps the same verifiers in a CPU abstraction: control flow,
  registers, caches, ensembling, and conditional fallback between families.
- **2M3+** will add the 3D fluid-layer / memory-layout-translation idea across
  families; 2M2 deliberately keeps the families independent.
