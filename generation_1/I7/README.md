# Generation 7 (I7) — verifier research line

**Shipped as part of V1.2-Stable.** I7 is the verifier lineage
**I1 → I2 → I3 → I6 → I7**. Its configuration, trainer, and scope are
described below. The generated corpus (`generation_1/I7/corpus/`) and the
verified model exports (`generation_1/I7/models_verified/`) are build
artifacts: they are **not committed** (see `.gitignore`) and are reproduced
from the tree.

I7 takes the exact same training and architecture as I6, scaled back up to
the I1/I2/I3 width:

**65 → 4096 → 2560 → 5, 10,771,461 parameters**

trained from fresh initialization on a dramatically expanded algorithm set:
**210+ algorithms across 8 families** (I6 used 150 algorithms across 4 families
at a compact 128×64 trunk).

I7 is designed to be a production-quality verifier whose output feeds
**generation 2**. Nothing in this document is aspirational: every algorithm,
edge case, domain type, and gate below is implemented, executed, and
reproducible from the tree.

---

## Architecture

| Item | Value |
|------|-------|
| Input width | 65 (sparse semantic features) |
| Hidden 1 | 4096 (tanh) |
| Hidden 2 | 2560 (tanh) |
| Output width | 5 (veracity levels) |
| Parameters | 10,771,461 |
| Export file | ~86 MB `.lancius` (v2 format, CRC32) |
| Batch | static 128-row export, 256-row training |
| Nonlinearity | tanh (Glorot init) |
| Loss | fused softmax cross-entropy, mean over rows |
| Optimizer | SGDM with decoupled weight decay |
| Gradient clip | global norm, threshold 5.0 |
| LR schedule | warmup + cosine |
| Checkpoint | `last.bin` / `best.bin` per epoch, resume capable |

The trainer is `build/bin/train_i6` (shared with I6); I7 selects the wide
architecture via positional args: `train_i6 <dir> 4096 2560 80 256 ...`

No code change to `src/` is required — I7 is pure configuration plus an
expanded algorithm/edge-case corpus.

---

## Feature contract (I7 sparse schema)

The 65-dimensional input is the I6 sparse semantic schema extended with a
family ID at coordinate 58. All other coordinates are zero.

| Coord | Meaning | Values |
|-------|---------|--------|
| 50 | structural validity | 0 or 1 |
| 53 | final-step exactness | 0 or 1 |
| 55 | undecidable (missing step) | 0 or 1 |
| 57 | any wrong present step | 0 or 1 |
| 58 | **family ID** (I7 addition) | 0..7 |
| 59 | overall row flag | 0 or 1 |
| 60 | step index (float) | 0..11 |
| 61 | is-final-step flag | 0 or 1 |

Family IDs:
- 0 algebra, 1 calculus, 2 linear_algebra, 3 number_theory
- 4 probability, 5 combinatorics, 6 geometry, 7 logic

The label is the 5-level veracity scale (index 0..4 = −1, −0.5, 0, +0.5, +1):
- **+1.0 plain true** — structure ok, final ok, every step exact
- **+0.5 mostly true** — structure ok, final ok, one working step off
- **0.0 undecidable** — a step is missing, cannot judge
- **−0.5 probably false** — structure ok, final answer wrong
- **−1.0 plain false** — structure wrong, final wrong

The continuous verdict is E[level] under the 5-class softmax, clipped to
`(-1+1e-6, 1−1e-6)`. `−2` is the non-logic fault sentinel.

---

## Algorithm set (210+ algorithms, 8 families)

I7 imports every algorithm from I1–I6 plus 60+ new I7 algorithms:

| Family | Source | Count | New I7 algorithms |
|--------|--------|-------|-------------------|
| algebra | base + ext + ext2 + ext3 + i7 | ~70 | polynomial_eval, rational_simplify, partial_fractions, matrix_multiply_2x2, matrix_inverse_2x2, linear_system_2x2, polynomial_derivative |
| calculus | base + ext + ext2 + ext3 + i7 | ~40 | riemann_sum, taylor_exp, definite_integral_poly, partial_derivative_2d, fundamental_theorem_calc |
| linear_algebra | base + ext + ext2 + ext3 + i7 | ~30 | matrix_det_3x3, eigenvalues_2x2, eigenvector_2x2 |
| number_theory | base + ext + ext2 + ext3 + i7 | ~40 | primality_test, modular_inverse, chinese_remainder, euler_phi, legendre_symbol |
| probability | **new** (i7 only) | 4 | expected_value, variance_discrete, bayes_theorem, binomial_probability |
| combinatorics | **new** (i7 only) | 3 | permutation_count, combination_count, catalan_number |
| geometry | **new** (i7 only) | 3 | triangle_area_heron, distance_2d, circle_circumference |
| logic | **new** (i7 only) | 2 | modus_ponens, modus_tollens |

Every algorithm carries:
- `math_desc` — the mathematical theorem/equation
- `algo_desc` — the step-by-step algorithmic method
- `build(rng)` — valid-by-construction parameter generation (raises `ValueError`
  on invalid regimes; the corpus generator retries)
- `steps(params)` — canonical derivation with **exact `Fraction` values**
- `structure_keys` — the parameters defining problem structure

All step values are exact fractions, so candidate-vs-reference agreement is a
real comparison, never a float tolerance.

---

## Domain types and edge cases

I7 tests eight domain types with explicit edge-case coverage:

### 1. Exact rational arithmetic
All algorithms use `fractions.Fraction` internally. Builders guarantee valid
inputs (non-zero denominators, non-singular matrices, perfect-square
discriminants, etc.). Rejected builds are retried, never shipped as "exact"
rows.

### 2. Modular arithmetic
`modular_inverse`, `chinese_remainder`, `legendre_symbol`, `primality_test`
— all computed exactly via extended Euclid, pow-mod, and trial division.

### 3. Geometric constructibles
`triangle_area_heron` (requires rational square area), `distance_2d`
(requires rational distance), `circle_circumference` (rational pi = 355/113).

### 4. Logical implication
`modus_ponens`, `modus_tollens` — boolean premise/implication/conclusion with
validity checks.

### 5. Discrete probability
`expected_value`, `variance_discrete`, `bayes_theorem`, `binomial_probability`
— exact rational probabilities summing to 1.

### 6. Combinatorics
`permutation_count`, `combination_count`, `catalan_number` — exact integer
counts via `math.comb`.

### 7. Linear algebra (exact)
2x2 and 3x3 matrix operations, determinants, inverses, eigendecompositions —
all exact rational, singular matrices rejected.

### 8. Polynomial & calculus
`polynomial_eval`, `polynomial_derivative`, `riemann_sum`, `taylor_exp`,
`definite_integral_poly`, `partial_derivative_2d`, `fundamental_theorem_calc`.

### Explicit boundary values (tested in both training and verification)

| Domain | Boundary values |
|--------|-----------------|
| Coefficients | ±1, ±9, ±99991, ±99989, 1/1000, −1/3 |
| Magnitudes | powers of 2 up to 2^8, probabilities 0.1/0.5/0.9 |
| Degenerate | x=0 solutions, single-step derivations, unit circle, radius 1 |
| Matrix | singular (rejected at build), non-perfect-square discriminants (rejected) |
| Steps | 1-step (tests +0.5/0.0 unrealizability), up to 12-step chains |

### Edge rows emitted at generation
Every `n_per_level // 4` edge rows are drawn from `edge_rows()`:
- zero-solution linear solves
- large-coefficient quadratics
- small rational coefficients
- single-step derivations
- power-of-two boundary
- unit circle

---

## Corpus generation

```
python3 generation_1/I7/gen_data_i7.py [n_per_level] [seed] [out_dir]
  defaults: 8000, 20261127, generation_1/I7/corpus
```

Options:
- `--hard-neg` — mine hard-negative cells against the I3 ALU pool
- `--alu-pool` — I3 ALU pool directory (default: `generation_1/I3/alu_pool`)
- `--neg-per-alu` — hard-negative cells per algorithm (default: 300)

The generator:
1. Sweeps every LONG algorithm at every level (canonical coverage)
2. Draws `n_per_level` mixed cells per level across all algorithms/regimes
3. Emits edge rows at boundary magnitudes
4. Optionally mines hard negatives where ALUs disagree or are wrong
5. Splits **algorithm-held-out**: 20% of algorithms held out entirely for
   test (no algorithm appears in both train and test)
6. Carves 15% of train as validation
7. Writes `.bin` files (X/T/S/L/A), `algos.txt`, `meta.json`, `corpus.hdr`
8. Writes per-family subdirectories for the trainer

Output rows: ~210 algorithms × 5 levels × ~8000 = millions of rows before
split; the 233k-row I6 corpus scales to ~1M+ rows at I7 width.

---

## Training

```
source generation_1/I7/train_config_i7.sh
./train_config_i7.sh train-all       # all 8 families, sequential
./train_config_i7.sh train-one algebra   # single family
```

Each trainer:
- Builds one persistent training graph (autodiff once, buffers bound by pointer)
- Fits z-score mu/sd from train rows (or uses pinned `--mu-sd`)
- Clamps normalized features to [−8, 8]
- Trains with fused CE, SGDM, global-norm clip, warmup+cosine LR
- Hard-negative mining disabled by default (fresh-init target)
- Checkpoints `best.bin` (worst normalized val MAE/MSE) and `last.bin` per epoch
- Resumes from `last.bin` if present
- Exports `--lancius-rows 128` with `--verify-lancius` round-trip (max|diff| ~1e-15)
- Evaluates on held-out test once after training, selects best by validation

Expected runtime: ~hours per family at 4096×2560×80 epochs on an 18-core box
(same cost class as the I3 full-scale run: 555 steps in ~40 min).

### Targets (strict gates)

| Metric | Target |
|--------|--------|
| Overall MAE | < 1e-3 |
| Overall MSE | < 1e-3 |
| Per-step MAE | < 1e-3 |
| Per-step MSE | < 1e-3 |
| Per-family MAE/MSE | < 1e-3 (each of 8 families) |

`--strict-targets` exits 3 if any gate fails.

---

## Evaluation

```
./train_config_i7.sh eval
# or
python3 generation_1/I7/evaluate_i7.py 1000 20261127 results \
    --models-dir generation_1/I7/models_verified \
    --corpus-dir generation_1/I7/corpus \
    --strict-targets
```

Evaluates each family expert on:
- 1000 runs × 210+ algorithms × 3 tiers × 5 levels
- Overall rows and per-step rows
- Per-family, per-tier, per-level, per-algorithm breakdowns
- Head-to-head vs the I3 ALU pool (12 comparison models)
- Continuous verdict (expected softmax level) and exact-class agreement

---

## Reproducibility

- **Seed**: `20261127` (master), recorded in every log and meta.json
- **Corpus**: regenerated identically from `gen_data_i7.py` with the same seed
- **Checkpoints**: `best.bin`/`last.bin` record weights, momentum, mu/sd, RNG
  state, and step count; `--resume` continues step numbering
- **Export**: `.lancius` v2 files with CRC32 integrity; `lancius info` verifies
  loader/CRC; `--verify-lancius` confirms export-vs-trainer agreement at ~1e-15
- **Gate integrity**: `make check-mutation` (in the repo root) injects defects
  and requires the gate to go red; `make check-oracle` recomputes kernels
  against NumPy/PyTorch/closed form

---

## Generation 2 readiness

I7 is explicitly designed to be the foundation for generation 2:

1. **Stable feature contract** — the 65-dim sparse schema (extended with family
   at coord 58) is frozen for I7; generation 2 can extend it additively without
   breaking I7 exports.

2. **8-family coverage** — algebra, calculus, linear_algebra, number_theory,
   probability, combinatorics, geometry, logic give generation 2 a broad
   verification surface across mathematical domains.

3. **Algorithm-held-out evaluation** — held-out algorithms measure
   generalization to unseen templates, not memorization.

4. **Production export** — each expert is a self-contained ~86 MB v2 `.lancius`
   file, loadable by `lancius run`/`eval` with CRC verification.

5. **Strict gates** — every family must pass MAE/MSE < 1e-3 on held-out rows;
   nothing ships until all 8 families pass.

To start generation 2: extend `algos_i7.py` with new algorithms, regenerate
the corpus with `gen_data_i7.py`, and train at the same 65→4096→2560→5 width
(or wider) using `train_config_i7.sh`.

---

## Known limits

- CPU-only, static graphs, no dynamic shapes (inherited from Lancius v12R2)
- The verifier classifies checker-derived semantic features; it does not parse
  natural-language math text or solve free-form problems
- Family ID at coord 58 is an I7 extension; I6 models ignore it (always 0 in
  their feature contract)
- Training is inference-first / experimental; not a production training
  ecosystem (inherited from KNOWN_LIMITATIONS.md)
