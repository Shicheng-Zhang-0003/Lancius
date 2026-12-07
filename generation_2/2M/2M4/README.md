# 2M4 / 1I8 — 64-ALU Combined AFDE System

**2M4** is the combined generation: a Qwen Control Unit driving **64 Lancius
verifier ALUs** (8 families x 8 clones) with the Asymmetric FDE (AFDE) cycle,
plus the 3D graph-expansion layer reserved for 2M3+. It is the runtime
counterpart of 2M3 and the training/validation counterpart of 2M1/2M2.

## What is in the box

| Component | Purpose |
|-----------|---------|
| `solve.py` | CU-controlled AFDE chatbot / solver (64-ALU ensemble) |
| `plugin/alu_verify_inprocess.c` | In-process bridge: 64 clone slots (one graph shared per family when clone payloads alias), ensemble API |
| `plugin/graph3d.c` | Graph-expansion layer: encode, decode, sample, traverse, memory |
| `scripts/graph3d_train.py` | Label-preserving graph3d target generation + I7 fine-tune |
| `scripts/prepare_models.sh` | Builds `models/alu_<fam>_clone<1..8>.lancius` |
| `scripts/eval_2m4_all.py` | Per-family accuracy / MAE on the I7 corpus |
| `scripts/stress_2m4.py` | 64-ALU integrity, answer-soundness probes, AFDE gate tests, timings, memory |
| `scripts/test_math_contract.py` | Feature-level regression tests for the verification contract (no models) |
| `scripts/test_graph3d_consistency.py` | graph3d encode/decode + MU/SD table consistency tests |

## 64-ALU model tree

The combined model is **8 families x 8 clones = 64 ALUs**, the same shape as
2M3:

```
generation_2/2M/2M4/models/
    alu_algebra_clone1..8.lancius
    alu_calculus_clone1..8.lancius
    ...
    alu_probability_clone1..8.lancius
```

`VERIFYALL` / `lancius_verify_ensemble()` runs all 8 clones of a family and
returns the **median** (mean of the two middle verdicts) fluid verdict,
matching the 2M2 CPU instruction.

**Honest clone status:** the shipped tree currently has **8 distinct trained
payloads**, one per family, symlinked into 8 clone slots each — the clones
are aliases, not independently trained models. The runtime detects aliasing
(`clones_are_aliases` in `solve.py`) and shares one loaded graph per family
(~690 MB, ~2 s) instead of loading identical weights 64 times (~5.5 GB);
for aliased trees the verdicts are identical either way. Until distinct
per-clone models exist, the 8-clone median is one model's verdict repeated
8×, not an ensemble in any statistical sense. `prepare_models.sh` and the
stress test report this loudly (`LANCIUS_REQUIRE_DISTINCT_CLONES=1` makes
both fail unless all 64 payloads differ).

Model sources are the retrained 1I8 graph3d models in
`generation_2/2M/2M4/models_trained/<family>/`. `prepare_models.sh` symlinks
those into the canonical clone names (use `--copy` for a self-contained tree).

**Family order (canonical):** `algebra, calculus, linear_algebra,
number_theory, probability, combinatorics, geometry, logic` — the I7 corpus
order (`generation_1/I7/gen_data_i7.py`), used for coord 58, the 2M2 ISA ids,
the bridge routing index and graph3d `y` alike. (An earlier audit found
alphabetical order in several places, mislabeling 6 of 8 families at
coord 58; the trained nets ignore coord 58, which hid it.)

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

The FDE revision loop runs on **any** problem (bounded by `--max-iters`),
not only the hardcoded demo set. The revision prompt deliberately does
**not** contain the expected answer — an earlier version leaked
`Expected final value(s): ...` into it, so the demo converged because the
CU was handed the answer. Each revision is re-derived from the problem
alone and re-judged by the ALU.

### Verification contract (what the ALU actually judges)

The 65-dim row is built by `generation_2/2M/2M1/feature_extractor.py` from
**(problem, claimed final answer)** only:

- The claimed answer is the last number in the final-answer segment of the
  CU output. Working/intermediate numbers never count: for
  `gcd(48, 18)`, `12` (first remainder) and `0` (last remainder) are wrong
  answers (verdict −0.5), only `6` passes. Both quadratic roots are
  acceptable (`x_plus`/`x_minus`); for slope problems the acceptable step
  follows the wording (slope vs intercept).
- Parameters come from explicit params, a `KNOWN_PROBLEMS` entry, or the
  deterministic parser (`gcd`, `mod`, 2×2 determinant, linear, quadratic,
  definite integral of a power, dot product, slope). **There is no random
  fallback instance** — an earlier version verified free-form problems
  against a fixed-seed random problem (correct answers failed, wrong ones
  passed).
- Unparseable problems and expression-answer algorithms (derivatives,
  expansions, 2×2 systems, …) **fail closed**: the row is undecidable
  (verdict ≈ 0.0, never accepted). A lone number cannot soundly verify an
  expression answer, so the system says so instead of guessing.
- Corpus accuracy (below) measures reproduction of the corpus label rule —
  the labels are a deterministic function of the same semantic predicates
  the nets see — not open-ended mathematical verification. The
  answer-soundness probes in `stress_2m4.py` and `test_math_contract.py`
  are the evidence for the live path.

## 3D graph layer

```
language space (Qwen text)
        | graph3d_encode
        v
graph space  x=64 predicate-pattern buckets, y=8 families, z=5 verdict levels
        | graph3d_sample
        v
ALU space    64 verifiers
```

Coordinates are computed from the **z-scored** feature vector (coords are
denormalized with the pinned corpus MU/SD, tables embedded in `graph3d.c`):

- `y` = I7 family id recovered from coord 58.
- `z` = feature-implied verdict level under the I6/I7 label contract
  (undecidable / structure-invalid / final-wrong / step-wrong / all-right).
- `x` packs the six semantic predicates into 6 bits. The sparse schema's
  coords 0–49 are always zero, so the features carry **no problem identity**
  to bucket by — x is a predicate-pattern bucket, not a problem bucket
  (the previous implementation summed coords 0–49 and always produced 0).

`graph3d_remember()` / `graph3d_recall()` persist verified answers to
`/tmp/2m4_memory.txt` (override with `LANCIUS_GRAPH3D_MEMORY`) for the
self-improvement loop. `graph3d_train.py` records
`coord_family_mismatches` in its stats so a family-order regression in
encode is caught at training time.

**Honest limit:** `graph3d_decode()` reconstructs a z-scored predicate
pattern whose label-oracle class equals the coordinate's z level — nothing
more. The sparse features contain no answer value, so no coordinate can be
decoded back into a candidate answer; traversal is a navigation/memory
layer, not an answer generator. Generation still comes from the CU (Qwen)
and the ALU candidate filter.

## Graph3d training

The earlier 1I8 run collapsed because `graph3d.c` emitted
`VERIFYALL R0, <integer>` instead of a family name: every graph sample
therefore returned `0.0`, and blending with `alpha = 0.5` halved every
target. (A later audit additionally found the runtime family order was
alphabetical while the corpus coord-58 ids use the I7 order above; that is
now unified on the corpus order everywhere, and `graph3d_train.py` asserts
encode recovers the right family id.)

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
python3 generation_2/2M/2M4/scripts/graph3d_train.py \
    --family algebra \
    --corpus-dir generation_1/I7/corpus \
    --models-dir generation_2/2M/2M1/models \
    --graph3d-plugin generation_2/2M/2M4/plugin/graph3d.so \
    --alu-plugin generation_2/2M/2M4/plugin/alu_verify_inprocess.so \
    --output generation_2/2M/2M4/models_trained/algebra/alu_algebra_graph3d.lancius \
    --n-samples 5000 --epochs 3 --lr 3.90625e-7 --lr-min 1.0 --warmup-frac 0 \
    --resume-from generation_1/I7/models_verified/algebra/best.bin
```

`--models-dir` is the **teacher** tree (`generation_2/2M/2M1/models`), not the
regressed `generation_1/I7/models_verified/*_graph3d` outputs.

## Build

```bash
make -j"$(nproc)"                       # liblancius + train_i6

gcc -Wall -Wextra -O3 -fPIC -std=c11 \
    -Iinclude -Igeneration_2/2M/2M4/plugin -shared \
    -o generation_2/2M/2M4/plugin/alu_verify_inprocess.so \
    generation_2/2M/2M4/plugin/alu_verify_inprocess.c \
    -Lbuild/lib -llancius -lm -lgomp -lpthread \
    -Wl,-rpath,"$(pwd)/build/lib"

gcc -Wall -Wextra -O3 -fPIC -std=c11 -shared \
    -o generation_2/2M/2M4/plugin/graph3d.so \
    generation_2/2M/2M4/plugin/graph3d.c -lm

./generation_2/2M/2M4/scripts/prepare_models.sh
```

## Run

```bash
# Interactive CU chatbot (alias trees auto-share one graph per family:
# ~2 s / ~0.7 GB; distinct payloads load independently)
python3 generation_2/2M/2M4/solve.py --chat

# One AFDE solve
python3 generation_2/2M/2M4/solve.py --problem "What is the gcd of 48 and 18?"

# Generative candidate filtering
python3 generation_2/2M/2M4/solve.py --problem "Solve x^2 - 5x + 6 = 0" --generate

# Force one graph aliased across the 8 clone slots (debug)
python3 generation_2/2M/2M4/solve.py --chat --shared-clones

# Calibrated demo
python3 generation_2/2M/2M4/solve.py --demo

# List supported algorithms / families
python3 generation_2/2M/2M4/solve.py --list-algos
```

Chat commands: `/help`, `/quit`, `/threshold <n>`, `/verify <family> <answer>`,
`/generate <problem>`, `/afde <problem>`, `/memory`, `/status`.

`/verify` uses the most recent problem in the conversation as context, since
the 65-dim feature extractor needs the problem description to build the
verification row.

## Validate

```bash
# Feature-contract regression tests (fast, no models)
python3 generation_2/2M/2M4/scripts/test_math_contract.py
python3 generation_2/2M/2M4/scripts/test_graph3d_consistency.py

# Per-family accuracy / MAE (shared clone graph, fast)
python3 generation_2/2M/2M4/scripts/eval_2m4_all.py \
    --models-dir generation_2/2M/2M4/models --n 200

# Full integrity + soundness + AFDE gate + memory + timing stress test
python3 generation_2/2M/2M4/scripts/stress_2m4.py --rows 100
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
| ALU count | 8 families x 8 clones = 64 slots (8 distinct payloads today) |
| Export file | `alu_<family>_graph3d.lancius` (~86 MB) |
| Load time | ~2 s shared (aliased tree) / ~12.5 s for 64 independent graphs |
| Ensemble latency | ~60 ms per 8-clone family pass (shared graph) |
| Graph dims | 64 x 8 x 5 = 2560 cells |

## Files

```
generation_2/2M/2M4/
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
│   ├── stress_2m4.py           # integrity + soundness + AFDE gate stress test
│   ├── test_math_contract.py   # verification-contract regression tests
│   └── test_graph3d_consistency.py  # graph3d encode/decode tests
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

- `graph3d_decode()` reconstructs a predicate pattern, not an answer;
  candidate generation still relies on Qwen.
- The 8 clones of a family currently share the same trained payload
  (8 distinct payloads in 64 slots). The runtime shares one loaded graph
  per family for aliased trees; the clone median has no ensemble diversity
  until per-clone models are trained. A fully independent 64-graph load
  needs about 5.5 GB of RAM.
- Answer-only verification covers single-number answers (gcd, mod,
  determinant, linear/quadratic roots, definite integrals of powers,
  dot products, series sums, slopes). Expression answers (derivatives,
  expansions, systems) and unparseable problems fail closed as
  undecidable rather than being guessed at.
- The deterministic parser covers the patterns listed in
  `parse_params_from_problem()`; anything else is unverifiable by design,
  not silently approximated.
- Corpus accuracy is reproduction of a deterministic label rule over the
  same predicates the nets receive (see "Verification contract"); treat
  the soundness probes, not the corpus metric, as evidence about live
  math verification.
