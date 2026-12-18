# 2MC2 — specialist creation models under the micromodel budget

Status (2026-12-17):

- **P0 frozen** — per-family report schema is in [`EVAL_CONTRACT.md`](EVAL_CONTRACT.md).
- **P1 partial** — per-family corpora exist for the five families with
  held-out test rows (algebra, calculus, linear_algebra, number_theory,
  geometry), produced by `scripts/prepare_family_pred_corpus_2mc2.py` as a
  byte-identical slice of the 2MC1 predicate corpus. This is the documented
  **fallback**, not corpus v2; the thin/absent families still need a
  regenerated split.
- **One pilot run, inconclusive** — `models_algebra/` is an old-objective
  29.66M MSE model stopped at epoch 5/20 (see below). It is not a result for
  the specialist design and does not pass any gate.
- **P2 small-tier baselines run (negative)** — four 1.647M MSE models
  (`algebra`, `calculus`, `linear_algebra`, `number_theory`) trained for
  the fixed 20 epochs and evaluated with the new
  `scripts/eval_creation_2mc2_pred.py`. All four are below the 2MC1 pooled
  baseline on bacc / false-valid / label-1 recall; no model passes the
  promotion gates and none is promoted. Details below.
- **Creation folded from the removed 2MC3 phase** — exact rational
  `poly_vector_create` task lives under [`creation/`](creation/): raw
  pure-model head 4/834 test accepted, decoder-enabled factor head
  834/834 checker accepted (with caveats), parser parity 20/20. No
  promotion claim.
- **No promoted family model and no evaluable claim yet.**

Canonical documents: this README is the execution plan and status;
[`DESIGN.md`](DESIGN.md) is the architecture proposal (decision-aligned head,
shared trunk, distillation); [`EVAL_CONTRACT.md`](EVAL_CONTRACT.md) is the
frozen report schema. Where this README and `DESIGN.md` differ, the staged
order here wins; the "one full 29.66M model per family" sketch is retired.

## Objective

For each I7 family that has an evaluable held-out split, train a
content-conditioned creation model that recreates the three masked
derivation predicates:

- `53` `final_exact`
- `57` `any_wrong`
- `61` `local_exact`

from an augmented content row, and map them to the I6 five-class label
(0 no-claim, 1 intermediate-wrong, 2 undecidable, 3 final-wrong, 4 exact).
The model is a **ranker/advisory signal**; the exact checker/oracle decides
acceptance. The aim is to beat the pooled 2MC1 baseline **where it is weak**
(worst-case per-algorithm recall, false-valid, calibration), not to re-earn
aggregate accuracy that is already saturated.

## Baseline: 2MC1 pooled predicate model

| item | value |
|---|---|
| Model | `2MC1/training_create_pred/best.bin`, 65→4096→7168→3, **29,659,139** params |
| Objective | MSE on the three predicates, masked inputs `53,57,61`, one pooled corpus |
| Test (n=10,733) | predicate MSE 0.02026, oracle agreement 0.989, bacc **0.993**, false-valid 0.015 |
| Label-1 producibility | **created 936 times, recall 0.935** (2MC1 content model; the 0/13,287 figure is the *sparse-context* ablation, not this model) |
| Export | `models/create_2mc1_content.lancius`, verify maxrel 5.9e-15 |
| Known weak spots | per-algo worst cases, e.g. `algebra/partial_fractions` label-1 recall 0.50 (n=305, 10 label-1 rows); `calculus/inflection_cubic` bacc 0.959 |
| 1.2M probe | same objective/features, bacc 0.996, label-1 recall **0.977** — the 30M does not dominate the small model |

Consequences for 2MC2:

- The pooled model is already strong in aggregate; parity at aggregate level
  (bacc ≥0.99) is a weak gate. Gate on per-algo floors, false-valid and
  label-1 recall.
- The 2026-12-17 `DESIGN.md` motivation is corrected: a conditional-mean
  **MSE head does create label 1** once content coords and row-local
  residuals exist. The decision-aligned head is a hypothesis for calibration
  and false-valid, not a fix for a failed baseline.
- 29.66M × 8 families ≈ 237M params contradicts the micromodel genes. Measure
  smaller tiers first.

## The algebra pilot (2026-12-17, not a result)

`models_algebra/` (29.66M, MSE head, `--mask-inputs 53,57,61`) trained on the
byte-identical algebra slice and was stopped at epoch 5 of 20:

| epoch | 2MC2 algebra val MSE | 2MC1 pooled val MSE (same arch) |
|---:|---:|---:|
| 4 | **0.0712** (best) | 0.0546 |
| 5 | 0.0728 (worse) | 0.0276 |
| 20 | — | 0.0186 |

train MSE stayed ~0.30 while val rose after epoch 4: a 29.66M model on 17k
rows is overfitting and data-starved, and is worse than the pooled baseline
at matched epochs. The run started before P0/corpus audits and has no
evaluation (no bacc, agreement, false-valid, label-1 recall, or export
check). It is evidence for right-sizing, not against specialists.

Its launch log `training_queue.log` records `rc=127` for the three queued
families: the old `scripts/run_families.sh` changed to `generation_2/`
instead of the repository root, so `build/bin/train_create` was not found.
The launcher now resolves the root with `git rev-parse --show-toplevel`,
checks the binary and corpus directories, and supports `DRY_RUN=1`.

## Data reality (blocking constraint)

Fallback slices from `2MC1/corpus_create_pred` (80,871 rows, 183 algos,
algorithm-held-out, seed 20261207; `scripts/prepare_family_pred_corpus_2mc2.py`):

| family | id | train rows | val rows | test rows | test algos | total algos | status |
|---|---:|---:|---:|---:|---:|---:|---|
| algebra | 0 | 17323 | 3115 | 2501 | 9 | 49 | slice written |
| calculus | 1 | 11351 | 1844 | 3382 | 9 | 41 | slice written |
| linear_algebra | 2 | 8183 | 1521 | 2031 | 8 | 36 | slice written |
| number_theory | 3 | 14863 | 2621 | 2039 | 9 | 45 | slice written |
| probability | 4 | 3089 | 578 | 0 | 0 | 4 | skipped: no test |
| combinatorics | 5 | 2394 | 441 | 0 | 0 | 3 | skipped: no test |
| geometry | 6 | 266 | 21 | 780 | 1 | 3 | slice written; thin train/val, 1 test algo |
| logic | 7 | 2153 | 375 | 0 | 0 | 2 | skipped: no test |

Facts that still block claims:

- 3 families (probability, combinatorics, logic) have **no held-out test
  rows**; geometry has one test algorithm and 21 val rows. Half the roster
  cannot support a per-family claim as currently split.
- 4 families have ≤4 algorithms total, too few for a fixed algorithm holdout.
- 8 byte-identical cross-algo duplicate rows exist in the current content
  corpus (number_theory, 0.075%, no measured metric impact) — dedup in v2.
- The fallback slice does **not** fix any of the above; it only selects rows.
- The 2MC1 pooled model remains the fallback wherever per-family data is too
  thin.

## Plan

### P0 — Evaluation contract (done, frozen)

Schema frozen in [`EVAL_CONTRACT.md`](EVAL_CONTRACT.md). Add per-algo
worst-case rows to the report (this is where 2MC1 is weak).

### P1 — Corpus v2 (in progress; fallback written)

Preferred strategy (still to do):

1. Regenerate content rows with `gen_corpus_2mc1_content.py` logic extended
   to emit **per-family algorithm-holdout splits** (or a deterministic
   per-family split manifest): hold out ≥1 algorithm for test when possible,
   else leave-one-algo-out folds.
2. For families with <4 algos (logic=2, combinatorics=3, geometry=3,
   probability=4): use **leave-one-algo-out folds** and report per-fold; do
   not claim a fixed holdout where none exists.
3. Deduplicate byte-identical rows across algos before splitting; log
   duplicates.
4. Emit the standard corpus layout (`{train,val,test}.{X,Y}.bin`,
   `corpus.hdr`) plus `meta.json` and `test.L.bin`/label mapping.
5. Audit per family: residual zero-ness == checker predicates; zero-content
   rows reproduce sparse labels; no param/row/algorithm leak across splits;
   label-1 present in test where the family has label-1 rows.

Fallback (done): `scripts/prepare_family_pred_corpus_2mc2.py --all` slices
the existing corpus, writes `meta.json`, `L/A/S` files, and asserts
algorithm-disjointness; families without test rows are skipped with a
warning. The slice is reproducible from the recorded source SHA-256 values.

### P2 — Right-sized baselines before architecture (next)

For the four large families with usable test rows (algebra, calculus,
linear_algebra, number_theory), train the **existing** MSE objective at
small and large tiers and evaluate with the existing 2MC1 eval/stress code:

| tier | shape (initial) | rationale |
|---|---|---|
| small | 65→1024→1536→3 (~1.6M) or 65→2048→3072→3 (~6.4M) | 2MC1 1.2M probe beat the 30M on label-1 recall |
| large | 65→4096→7168→3 (~29.7M) | parity comparison with the pooled baseline |
| tiny (geometry only, later) | 65→256→256→3 (~0.07M) to 65→512→768→3 (~0.4M) | <300 train rows, 1 test algo |

Run full 20 epochs for each; do not promote a model from a partial run.
Thresholds and promotion margin are fixed before training:
`bacc >= pooled family bacc`, `false-valid <= pooled`, label-1 recall
`>= pooled + 0.01`, and no per-algo (n>=100) bacc below 0.90. A model that
does not beat pooled on its family is recorded as a negative result and
not promoted.

**Small-tier run (2026-12-17).** Four fresh `65 -> 1024 -> 1536 -> 3`
models (1,646,595 params each), `--mask-inputs 53,57,61 --seed 20261217
--lr 0.02`, batch 256, full 20 epochs, evaluated on the fallback slices by
`scripts/eval_creation_2mc2_pred.py`; pooled reference is the 29.66M 2MC1
model on the same rows (logs/JSON under each gitignored
`training_create_2mc2_<family>_small/`):

| family | n | small predMSE / agree | small bacc | small false-valid | small label-1 recall | content drop | pooled bacc / fvalid / l1rec | per-algo worst (n>=100) | export maxrel | verdict |
|---|---:|---|---:|---:|---:|---:|---|---|---:|---|
| algebra | 2501 | 0.0240 / 0.9784 | 0.9817 | 0.0366 | 0.8915 | 0.1388 | 0.9932 / 0.0136 / 0.9340 | `partial_fractions` bacc 0.9353, l1rec 0.458, fv 0.129 | 1.446e-15 | **fail** (worse than pooled) |
| calculus | 3382 | 0.0570 / 0.9320 | 0.9499 | 0.0967 | 0.6489 | 0.0884 | 0.9880 / 0.0239 / 0.8865 | `inflection_cubic` bacc 0.8909, l1rec 0.464, fv 0.218 | 1.324e-15 | **fail** (worse than pooled; drop<0.10) |
| linear_algebra | 2031 | 0.0678 / 0.8907 | 0.9212 | 0.1575 | 0.5256 | 0.0864 | 0.9919 / 0.0162 / 0.9487 | `idempotent_tr` bacc 0.8938, l1rec 0.375, fv 0.212 | 2.151e-15 | **fail** (worse than pooled; drop<0.10) |
| number_theory | 2039 | 0.0416 / 0.9475 | 0.9605 | 0.0637 | 0.8039 | 0.1501 | 0.9972 / 0.0056 / 0.9657 | `repunit_mod` bacc 0.9038, l1rec 0.875, fv 0.071 | 1.947e-15 | **fail** (worse than pooled) |

What this records honestly:

- Every small model loses to the 2MC1 pooled baseline on its family's bacc,
  false-valid rate and label-1 recall; none is promoted. Algebra and
  number_theory are closest and still clearly behind; calculus and
  linear_algebra are far behind on false-valid/label-1 recall.
- Per-algo bacc floor (>=0.90): algebra and number_theory pass (barely for
  `repunit_mod`); calculus (`inflection_cubic` 0.8909) and linear_algebra
  (`idempotent_tr` 0.8938) fail.
- Content-permutation relative drop >=0.10 passes for algebra (0.1388) and
  number_theory (0.1501), fails for calculus (0.0884) and linear_algebra
  (0.0864). Control baccs: algebra 0.8429 permuted / 0.8814 zeroed /
  0.9419 context-permuted; calculus 0.8615 / 0.8858 / 0.9212;
  linear_algebra 0.8348 / 0.8529 / 0.8706; number_theory 0.8104 / 0.8487 /
  0.9081.
- Exports all verify with maxrel <= 2.2e-15 (<= 1e-9 gate).
- No label collapse: created histograms are
  algebra `[558,189,463,134,1157]`, calculus `[704,202,727,147,1602]`,
  linear_algebra `[397,123,375,148,988]`, number_theory
  `[472,182,404,130,851]`; label-1 recall is reported rather than hidden.
- Large-tier per-family models are not run here; the 29.66M pooled model is
  the baseline above. Geometry remains thin/1-test-algo; probability,
  combinatorics and logic still have no test rows.

### P3 — Decision head A/B (after P2 baselines)

- Wire a BCE-with-logits head (`lancius_bce_with_logits` already exists
  and is audited; `train_create` is MSE-only today) or reuse a five-class
  classifier path. The 2MC1 five-class corpus `corpus_content_masked` is
  available for this A/B.
- Three logits with sigmoid thresholds calibrated on val, or a 5-class
  softmax head; report reliability/ECE as well as the contract metrics.
- A/B against the P2 MSE model on the same splits and seeds before changing
  the pooled or per-family objective.

### P4 — Shared trunk, family heads, distillation (only on P2/P3 evidence)

As in [`DESIGN.md`](DESIGN.md): one trunk plus small per-family heads keyed
by the family embedding, initialized/distilled from the pooled 2MC1 model.
Hard-negative mining uses the exact checker to build easier-to-confuse
predicate flips from existing rows. **Rejection sampling / self-training
requires a candidate generator that proposes new claims; the fixed I7
corpus cannot supply that by itself — specify the generator before
promising this round.** Seed ensembles (3–5) are compared with their best
member; report the spread.

Nothing in P3/P4 is implemented yet; do not describe it as landed.

### P5 — Evaluation, stress, promotion

Reuse `2MC1/scripts/eval_creation_2mc1_pred.py` and
`stress_creation_2mc1_pred.py` parameterized by family/corpus/checkpoint/
export, or add `scripts/eval_creation_2mc2_*.py` (planned).

Per-family stress minimum: finite metrics; bacc/false-valid gates; label-1
producible where the class exists in test; determinism + reload; content
permutation / content zero / context permutation controls; noise 0.01/0.1;
zeroing 10/50%; OOD finite outputs; no label collapse; sparse parity
(content zeroed + true predicates => exact sparse label); export maxrel
≤1e-9; scrambling masked raw coords => identical outputs; NaN/Inf masked
raw coords => finite identical.

The report table has one row per family:

| family | tier | params | test n | bacc | agree | false-valid | label-1 recall | content drop | prior | per-algo worst | export maxrel | verdict |

Track-gate note (unchanged): absolute content-permutation bacc ≤0.65 is
unreachable on the I7 schema (unmasked sparse coords alone give 0.849);
report **relative** collapse (drop ≥0.10 and ≤ content-free prior) and both
numbers. Creation stays advisory.

### Creation task folded under 2MC2 (former 2MC3)

The separate 2MC3 phase is removed; its half-integer pilot is archived
(gitignored) under `creation/pilot_2mc3/` and the work now lives under
[`creation/`](creation/). The rational `poly_vector_create` task uses exact
`t0 = p/q` parsing, denominator/magnitude-held-out splits (train q 1..6,
val q 7..8, unseen q 9..12, extrapolated |p|, huge q/p, zero), and reports
two paths separately: a **pure-model** raw-coefficient head (4/834 test
checker-accepted) and a **decoder-enabled** factor head whose decoder uses
prompt `(p, q)` to expand exact factors (834/834 accepted; learned part is
mainly `distinct`, with prior control also accepted through the injected
root). Parser Python/C parity is 20/20 and the live stress battery passes
31/31 pipeline (factor) / 20/31 (raw). No promotion claim; see
[`creation/README.md`](creation/README.md) for contract, controls and
caveats.

## Gates (targets, not lowered)

| Gate | Target |
|---|---|
| Content-permutation control | drop ≥0.10 vs clean and land ≤ content-free prior (both reported) |
| Held-out discrimination | per-family bacc ≥ 2MC1 pooled on that family; per-algo (n≥100) bacc ≥ 0.90 |
| False-valid rate | ≤ 2MC1 pooled on that family |
| Label-1 producibility | recall > 2MC1 pooled on that family (where label-1 exists in test) |
| Masked-input invariance | exact (0.0) under masked-coord scrambling / NaN-Inf |
| Label distribution | max class share <0.80; all present classes produced |
| Export | maxrel ≤ 1e-9 vs checkpoint |
| C↔Python parity | bit-exact rows for every extractor change |

## Execution order (when authorized)

1. Prepare and audit per-family slices (done for 5 families); plan corpus v2
   for the 4 thin/absent families.
2. Run the P2 right-sized baselines on the four evaluable large families,
   one at a time, with logs; evaluate and stress each.
3. A/B the decision head (P3) on the pooled corpus.
4. Only then build the shared-trunk/family-head trainer (P4) and re-evaluate.
5. Update `../README.md` roster and `MATHEMATICS` status with evidence.

## Layout

```
generation_2/2MC/2MC2/
  README.md                            # this plan + status
  DESIGN.md                            # architecture proposal (not implemented)
  EVAL_CONTRACT.md                     # frozen P0 report schema
  scripts/
    prepare_family_pred_corpus_2mc2.py # family slices + meta/L/A/S (works)
    run_families.sh                    # fixed queue; DRY_RUN=1 supported
    eval_creation_2mc2_pred.py         # per-family contract evaluator
  creation/                            # folded former 2MC3 rational creation task
    README.md                          # task contract, splits, results
    scripts/                           # corpus, evaluator, stress, parity check
  corpus_family_<id>_<name>/           # gitignored; generated slices
  training_create_2mc2_<family>_small/ # gitignored; small-tier checkpoints
  models/                              # gitignored; generated exports
  models_algebra/                      # gitignored pilot (5/20 epochs only)
  training_algebra.log                 # pilot log (untracked)
  training_queue.log                   # failed old queue log (untracked)
```

Reproduce the slices:

```bash
python3 generation_2/2MC/2MC2/scripts/prepare_family_pred_corpus_2mc2.py --all
```

Planned training command (one family at a time; not run by the reconciliation):

```bash
DRY_RUN=1 generation_2/2MC/2MC2/scripts/run_families.sh algebra
generation_2/2MC/2MC2/scripts/run_families.sh algebra
```

With no arguments the launcher runs `algebra calculus linear_algebra
number_theory` (geometry is thin and must be named explicitly), waits for
any running `train_create` between families, and stops on the first
non-zero exit. `H1`, `H2`, `EPOCHS`, `BATCH`, `LR`, `SEED`, `DRY_RUN` are
environment overrides; the current defaults are the P2 large tier
(4096/7168, 20 epochs, batch 256, lr 0.02, seed 20261217).

## Plan history

- 2026-12-08: 2MC2 scoped as one full creation model per I7 family.
- 2026-12-17 12:24: P0 contract frozen; per-family full-model plan written.
- 2026-12-17 13:06: `DESIGN.md` proposed shared trunk + decision head and
  superseded the per-family full-model sketch.
- 2026-12-17 13:12–13:30: algebra slice generated; 29.66M MSE pilot ran 5
  epochs and stopped; queue failed with `rc=127`. No eval.
- 2026-12-17 (this reconciliation): README rewritten as the single execution
  plan; baseline and pilot recorded; slice script and launcher committed.
- 2026-12-17: P2 small-tier baselines run for algebra/calculus/
  linear_algebra/number_theory; all below pooled, none promoted;
  `eval_creation_2mc2_pred.py` added. Former 2MC3 pilot absorbed into
  `creation/` as the rational `poly_vector_create` task; 2MC3
  phase removed; parser Python/C fixes + parity; exact checker results
  recorded (no promotion).
