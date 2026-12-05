# 2M4 / 1I8 — 64-ALU Combined AFDE System

**2M4** is the combined generation: a Qwen Control Unit driving **64 Lancius
verifier ALUs** (8 families x 8 clones) with the Asymmetric FDE (AFDE) cycle,
plus the 3D graph-expansion layer reserved for 2M3+. It is the runtime
counterpart of 2M3 and the training/validation counterpart of 2M1/2M2.

## What is in the box

| Component | Purpose |
|-----------|---------|
| `solve.py` | CU-controlled AFDE chatbot / solver (64-ALU ensemble) |
| `plugin/alu_verify_inprocess.c` | In-process bridge: 64 independent `.lancius` graphs, ensemble API |
| `plugin/graph3d.c` | Graph-expansion layer: encode, decode, sample, traverse, memory |
| `scripts/graph3d_train.py` | Label-preserving graph3d target generation + I7 fine-tune |
| `scripts/prepare_models.sh` | Builds `models/alu_<fam>_clone<1..8>.lancius` |
| `scripts/eval_2m4_all.py` | Per-family accuracy / MAE on the I7 corpus |
| `scripts/stress_2m4.py` | 64-ALU integrity, AFDE gate tests, timings, memory |

## 64-ALU model tree

The combined model is **8 families x 8 clones = 64 ALUs**, the same shape as
2M3:

```
generation_2/2M4/models/
    alu_algebra_clone1..8.lancius
    alu_calculus_clone1..8.lancius
    ...
    alu_probability_clone1..8.lancius
```

Each clone is a full, independently loaded Lancius graph. `VERIFYALL` /
`lancius_verify_ensemble()` runs all 8 clones of a family and returns the
**median** fluid verdict, matching the 2M2 CPU instruction.

Model sources are the retrained 1I8 graph3d models in
`generation_2/2M4/models_trained/<family>/`. `prepare_models.sh` symlinks
those into the canonical clone names (use `--copy` for a self-contained tree).

## AFDE cycle

```
FETCH     Qwen preliminary solve -> answer + confidence in [0, 1]
EXECUTE   one family x 8 clones -> median fluid verdict in [-1, 1]
DECODE    confidence >= theta AND verdict >= +0.8 -> ACCEPT
          otherwise                                -> full verify/revise FDE
WRITEBACK accepted or revised answer
```

The verdict scale is the softmax expected value over the five levels:

```
verdict = sum_i softmax(logits_i) * [-1, -0.5, 0, +0.5, +1]
```

The Control Unit stays in control. In chat, Qwen may emit
`[VERIFY <family> <candidate>]`; the system executes the 8-clone ensemble
mid-turn, replaces the tag with the verdict, and lets Qwen continue.

## 3D graph layer

```
language space (Qwen text)
        | graph3d_encode
        v
graph space  x=64 problem buckets, y=8 families, z=5 verdict levels
        | graph3d_sample
        v
ALU space    64 verifiers
```

`graph3d_remember()` / `graph3d_recall()` persist verified answers to
`/tmp/2m4_memory.txt` for the self-improvement loop.

**Honest limit:** `graph3d_decode()` currently reconstructs only the
coordinate probe channels (family, overall/structural flags, step index). It
does **not** regenerate a full answer vector, so traversal is a navigation
and memory layer, not an answer generator. Generation still comes from the
CU (Qwen) and the ALU candidate filter.

## Graph3d training

The earlier 1I8 run collapsed because of two bugs: the family map was not
alphabetical, and `graph3d.c` emitted `VERIFYALL R0, <integer>` instead of a
family name. Every graph sample therefore returned `0.0`, and blending with
`alpha = 0.5` halved every target.

The current trainer fixes both and is label-preserving:

1. Encode each sample to `(x, y, z)` with graph3d.
2. Ask the correct-family ALU ensemble for a verdict.
3. Use `target = alpha*label + (1-alpha)*alu_verdict` only when the ALU and
   label agree within `--graph-margin`; otherwise keep the label.
4. Fine-tune from the verified base I7 checkpoint with the pinned I7 MU/SD
   (`generation_1/I7/corpus/mu_sd.txt`) and a low constant LR.

Because the base I7 teacher is accurate on the corpus, targets stay close to
the true labels and the retrained ALUs retain base accuracy instead of
collapsing toward zero.

```bash
python3 generation_2/2M4/scripts/graph3d_train.py \
    --family algebra \
    --corpus-dir generation_1/I7/corpus \
    --models-dir generation_2/2M1/models \
    --graph3d-plugin generation_2/2M4/plugin/graph3d.so \
    --alu-plugin generation_2/2M4/plugin/alu_verify_inprocess.so \
    --output generation_2/2M4/models_trained/algebra/alu_algebra_graph3d.lancius \
    --n-samples 5000 --epochs 3 --lr 1e-4 --lr-min 1.0 --warmup-frac 0 \
    --resume-from generation_1/I7/models_verified/algebra/best.bin
```

`--models-dir` is the **teacher** tree (`generation_2/2M1/models`), not the
regressed `generation_1/I7/models_verified/*_graph3d` outputs.

## Build

```bash
make -j"$(nproc)"                       # liblancius + train_i6

gcc -Wall -Wextra -O3 -fPIC -std=c11 \
    -Iinclude -Igeneration_2/2M4/plugin -shared \
    -o generation_2/2M4/plugin/alu_verify_inprocess.so \
    generation_2/2M4/plugin/alu_verify_inprocess.c \
    -Lbuild/lib -llancius -lm -lgomp -lpthread \
    -Wl,-rpath,"$(pwd)/build/lib"

gcc -Wall -Wextra -O3 -fPIC -std=c11 -shared \
    -o generation_2/2M4/plugin/graph3d.so \
    generation_2/2M4/plugin/graph3d.c -lm

./generation_2/2M4/scripts/prepare_models.sh
```

## Run

```bash
# Interactive CU chatbot (loads all 64 ALUs, ~12 s / ~5.5 GB)
python3 generation_2/2M4/solve.py --chat

# One AFDE solve
python3 generation_2/2M4/solve.py --problem "What is the gcd of 48 and 18?"

# Generative candidate filtering
python3 generation_2/2M4/solve.py --problem "Solve x^2 - 5x + 6 = 0" --generate

# Low-memory debug: one graph aliased across the 8 clone slots
python3 generation_2/2M4/solve.py --chat --shared-clones

# Calibrated demo
python3 generation_2/2M4/solve.py --demo

# List supported algorithms / families
python3 generation_2/2M4/solve.py --list-algos
```

Chat commands: `/help`, `/quit`, `/threshold <n>`, `/verify <family> <answer>`,
`/generate <problem>`, `/afde <problem>`, `/memory`, `/status`.

`/verify` uses the most recent problem in the conversation as context, since
the 65-dim feature extractor needs the problem description to build the
verification row.

## Validate

```bash
# Per-family accuracy / MAE (shared clone graph, fast)
python3 generation_2/2M4/scripts/eval_2m4_all.py \
    --models-dir generation_2/2M4/models --n 200

# Full integrity + AFDE gate + memory + timing stress test (64 independent)
python3 generation_2/2M4/scripts/stress_2m4.py --rows 100
```

Accuracy uses the pinned z-score (`corpus/mu_sd.txt`, clamp at 8) before
calling the verifier; the raw corpus rows are not in model input space.

## Architecture

| Item | Value |
|------|-------|
| Input width | 65 (sparse semantic features) |
| Hidden 1 | 4096 (tanh) |
| Hidden 2 | 2560 (tanh) |
| Output width | 5 (veracity levels) |
| Parameters | 10,771,461 per ALU |
| ALU count | 8 families x 8 clones = 64 |
| Export file | `alu_<family>_graph3d.lancius` (~86 MB) |
| Load time | ~12.5 s for 64 independent graphs |
| Ensemble latency | ~45 ms per 8-clone family pass |
| Graph dims | 64 x 8 x 5 = 2560 cells |

## Files

```
generation_2/2M4/
├── solve.py                    # 64-ALU AFDE chatbot/solver
├── plugin/
│   ├── graph3d.h               # graph3d public API
│   ├── graph3d.c               # graph3d implementation
│   ├── alu_verify_inprocess.c  # in-process 64-ALU bridge
│   └── *.so                    # compiled plugins (gitignored)
├── scripts/
│   ├── graph3d_train.py        # graph3d target generation + fine-tune
│   ├── prepare_models.sh       # build 64-ALU tree
│   ├── eval_2m4_all.py         # corpus accuracy/MAE
│   └── stress_2m4.py           # integrity + AFDE gate stress test
├── models/                     # 64 clone symlinks (generated)
├── models_trained/             # retrained 1I8 models (generated)
└── README.md
```

## Relationship to earlier generations

| Generation | Focus |
|------------|-------|
| 2M1 | Flat verify-revise loop (Python) |
| 2M2 | C CPU with 64 ALUs, Qwen-as-CU |
| 2M3 | CU-controlled chatbot, AFDE gate |
| **2M4** | **64-ALU combined AFDE system with graph3d layer** |

## Known limitations

- `graph3d_decode()` is a coordinate probe, not a full generative decoder;
  candidate generation still relies on Qwen.
- The 65-dim feature extractor treats some numerically wrong answers as
  structurally valid (for example `12` and `6` share a feature vector for
  `gcd(48, 18)`). The ALU gate catches many but not all wrong answers.
- The 8 clones of a family currently share the same trained payload; they are
  independent graph instances, not independently seeded models.
- A full 64-ALU load needs about 5.5 GB of RAM.
