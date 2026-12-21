# 2MC2 — specialist creation models under the micromodel budget

Status (2026-12-17):

- **P0 frozen** — per-family report schema is in [`EVAL_CONTRACT.md`](EVAL_CONTRACT.md).
- **P1 partial** — per-family corpora exist for the five families with
  held-out test rows (algebra, calculus, linear_algebra, number_theory,
  geometry), produced by `scripts/prepare_family_pred_corpus_2mc2.py` as a
  byte-identical slice of the 2MC1 predicate corpus. This is the documented
  **fallback**, not corpus v2; the thin/absent families still need a
  regenerated split. **Corpus v2 is now written** by
  `scripts/prepare_family_pred_corpus_v2_2mc2.py`: deduplicated rows
  regrouped into per-family algorithm-holdout splits (fixed holdout for
  >=5-algorithm families, leave-one-algo-out folds for probability/
  combinatorics/geometry/logic), so every family has an evaluable
  held-out test set. It is a re-split of existing rows, not new instances
  (details under P1).
- **One pilot run, inconclusive** — `models_algebra/` is an old-objective
  29.66M MSE model stopped at epoch 5/20 (see below). It is not a result for
  the specialist design and does not pass any gate.
- **P2 small-tier baselines run (negative)** — four 1.647M MSE models
  (`algebra`, `calculus`, `linear_algebra`, `number_theory`) trained for
  the fixed 20 epochs and evaluated with the new
  `scripts/eval_creation_2mc2_pred.py`. All four are below the 2MC1 pooled
  baseline on bacc / false-valid / label-1 recall; no model passes the
  promotion gates. Details below.
- **P2 pooled-small baseline passes gates on four large families** — one
  1.647M `65->1024->1536->3` model trained on the pooled predicate corpus
  for 20 epochs (best step 4408) beats the 2MC1 pooled baseline on bacc,
  false-valid and label-1 recall for algebra, calculus, linear_algebra and
  number_theory, and passes the fixed gates + full stress (23/23) with
  export maxrel `1.989e-15`. Geometry ties the saturated 2MC1 baseline
  (1.0/0/1.0) so the `+0.01` label-1 recall margin is unreachable there; no
  downstream 2MC4 promotion is claimed.
- **P2/P3 improvement experiments (2026-12-17)** — warm restarts improve
  the scratch family models but still lose to the pooled-small baseline;
  weight-only fine-tuning from pooled-small (`--init-from`) ties it with no
  consistent gain; val-only threshold calibration improves all scratch
  models and lowers pooled-small false-valid; BCE-with-logits (`--bce`)
  improves ECE but loses discrimination to MSE, so MSE remains the
  baseline. Details below.
- **Creation folded from the former 2MC3 pilot** — exact rational
  `poly_vector_create` task lives under [`creation/`](creation/): raw
  pure-model head 4/834 test accepted, decoder-enabled factor head
  834/834 checker accepted (with caveats), parser parity 20/20. No
  promotion claim.
- **No family model wired downstream; creation remains advisory.** The
  pooled-small model is the P2 gate-passing baseline candidate on the four
  large families; probability/combinatorics/logic still have no test rows
  and geometry is a thin saturated tie.
- **Corpus v2 + retrained baselines (2026-12-20)** — per-family
  algorithm-holdout splits now exist for all eight families (folds for the
  four small ones), and the pooled v2 models were retrained: the 1.647M
  model is competitive or better than the 29.66M model on most families and
  passes 23/23 stress on the four fixed-holdout families. Only fold 0 of the
  small families is clean for the pooled models; no downstream promotion.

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

**Corpus v2 (2026-12-20): per-family algorithm-holdout regroup.** The new
`scripts/prepare_family_pred_corpus_v2_2mc2.py --all --pooled` regroups the
same audited rows (union of the pooled splits, no regenerated instances)
into per-family splits, so every family now has an algorithm-disjoint
held-out test set:

- Byte-identical rows are deduplicated first: 3,015 rows removed overall
  (including the 8 known cross-algorithm duplicates in number_theory).
  Per-family removed counts: algebra 653, calculus 692, linear_algebra 37,
  number_theory 1230 (8 cross-algo), probability 0, combinatorics 128,
  geometry 44, logic 231.
- Families with >=5 algorithms get one seeded split (test ~20%, val ~15%,
  assigned by algorithm; seed `20261220 + family_id`): algebra test 4688
  rows / 16 algos, calculus 3968 / 7, linear_algebra 2464 / 10,
  number_theory 4118 / 6; each test set keeps label-1 rows.
- probability (4 algos), combinatorics (3), geometry (3), logic (2) get
  leave-one-algorithm-out folds instead of a fixed holdout. For logic's
  folds the single remaining algorithm is split 80/20 by a stable CRC hash
  into train/val, so its train and val share one algorithm (recorded in
  meta; test stays algorithm-disjoint).
- The pooled v2 corpus (`corpus_v2_pooled`: train 45128 / val 14032 /
  test 18696) concatenates each family's first entry (fixed split or fold
  0). It keeps test algorithms family-disjoint but is not claimed
  instance-disjoint across families.
- Honest limits: v2 is a re-split, not new data; geometry fold 0 has only
  28 test rows (2 label-1), and fold sizes vary, so per-fold reporting is
  required for the <=4-algorithm families. The per-family v2 corpora live
  under gitignored `corpus_v2_family_<id>_<name>/` with `meta.json`
  provenance and overlap audits.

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

**Pooled-small baseline (2026-12-17, gate-passing on four large families).**
One `65 -> 1024 -> 1536 -> 3` model (1,646,595 params) trained on the pooled
`2MC1/corpus_create_pred` split (train 59,622 / val 10,516 / test 10,733),
`--mask-inputs 53,57,61 --seed 20261217 --lr 0.02`, batch 256, full 20
epochs; best step 4408 (val MSE 0.00608432). Export
`models/create_2mc2_pooled_small.lancius` verifies maxrel `1.989e-15`.
Overall pooled test (n=10,733): predMSE 0.00539, oracle agreement 0.995,
bacc **0.996**, false-valid 0.007, label-1 recall **0.979**, created hist
`[2299, 979, 2113, 888, 4454]`. Per-family default metrics:

| family | n | 2MC1 pooled bacc / fv / l1rec | pooled-small bacc / fv / l1rec | content drop | per-algo worst (n>=100) | stress | verdict |
|---|---:|---|---|---:|---|---|---|
| algebra | 2501 | 0.9932 / 0.0136 / 0.9340 | **0.9957 / 0.0086 / 0.9575** | 0.1604 | `partial_fractions` bacc 0.9647, l1rec 0.625 | 23/23 | **pass** (all gates) |
| calculus | 3382 | 0.9880 / 0.0239 / 0.8865 | **0.9928 / 0.0137 / 0.9681** | 0.1583 | `second_derivative` bacc 0.9767, l1rec 1.0 | 23/23 | **pass** (all gates) |
| linear_algebra | 2031 | 0.9919 / 0.0162 / 0.9487 | **0.9984 / 0.0032 / 0.9957** | 0.1949 | `scalar_mult` bacc 0.9925, l1rec 0.976 | 23/23 | **pass** (all gates) |
| number_theory | 2039 | 0.9972 / 0.0056 / 0.9657 | **0.9996 / 0.0008 / 0.9902** | 0.2160 | `chinese_remainder` bacc 0.9978, l1rec 0.889 | 23/23 | **pass** (all gates) |
| geometry | 780 | 1.0000 / 0.0000 / 1.0000 | **1.0000 / 0.0000 / 1.0000** | 0.2115 | `circle_circumference` bacc 1.0000, l1rec 1.0 | 23/23 | saturated tie (recall margin unreachable) |

Controls for the four large families (content-permuted / content-zeroed /
context-permuted bacc): algebra 0.8353 / 0.8814 / 0.5952, calculus 0.8345 /
0.8858 / 0.5973, linear_algebra 0.8034 / 0.8529 / 0.6156, number_theory
0.7836 / 0.8516 / 0.6253; geometry 0.7885 / 0.8542 / 0.6410. Stress battery
`scripts/stress_creation_2mc2_pred.py` passes 23/23 on all five slices
(determinism, controls, noise/zeroing, OOD finite, label distribution,
sparse parity, per-algo floor, export forward/scrambling/NaN-Inf invariance).
All fixed gates therefore pass on the four large evaluable families; no
downstream use is claimed and geometry remains a thin tie.

**Corpus v2 baseline (2026-12-20).** Retrained on `corpus_v2_pooled`
(train 45,128 / val 14,032 / test 18,696) with the same seed, lr, batch and
20 epochs: the 1.647M `65->1024->1536->3` model (best step 3168, val MSE
0.00981083, export maxrel `2.296e-15`) and the 29.66M
`65->4096->7168->3` model (best step 3168, val MSE 0.0193547, export
maxrel `4.250e-15`). Because v2 regroups the same rows, models trained on
the old split are contaminated on v2 test and are **not** used as
baselines; only these two v2-trained models are compared. Clean held-out
results (fixed-holdout families; fold 0 for the <=4-algorithm families):

| family | n | 1.647M bacc / fv / l1rec | 29.66M bacc / fv / l1rec | note |
|---|---:|---|---|---|
| algebra | 4688 | **0.9975 / 0.0049 / 0.9761** | 0.9972 / 0.0057 / 0.9689 | small ahead |
| calculus | 3968 | **0.9962 / 0.0076 / 0.9726** | 0.9950 / 0.0099 / 0.9452 | small ahead |
| linear_algebra | 2464 | **0.9951 / 0.0089 / 0.9615** | 0.9942 / 0.0116 / 0.9444 | small ahead |
| number_theory | 4118 | 0.9991 / 0.0019 / **0.9850** | **0.9993 / 0.0014** / 0.9812 | tie (large bacc/fv) |
| probability | 1283 | 0.9887 / 0.0190 / **0.9479** | **0.9905** / 0.0190 / 0.9167 | mixed |
| combinatorics | 1187 | 0.9924 / 0.0065 / **1.0000** | **0.9991 / 0.0000** / 0.9333 | mixed |
| geometry | 28 | 1.0000 / 0.0000 / 1.0000 | 1.0000 / 0.0000 / 1.0000 | saturated, tiny |
| logic | 960 | **0.9965 / 0.0070 / 0.9875** | 0.9930 / 0.0140 / 0.9375 | small ahead |

The 1.6M model is again competitive or better than the 29.7M model on most
families, reinforcing "parameter count is not the lever". Val-only
calibration on the fixed-holdout families improves test metrics (e.g.
calculus `0.9962/0.0076/0.9726` -> `0.9988/0.0024/0.9932`; linear_algebra
-> `0.9978/0.0034/0.9829`; number_theory -> `0.9998/0.0005/0.9850`; algebra
unchanged bacc). The 1.647M v2 model also passes the 23/23 stress battery on
all four fixed-holdout families. Only **fold 0** of the <=4-algorithm
families is clean for these pooled models; other folds' test algorithms
appear in pooled train/val, so per-fold models must be trained before those
folds are reported. Geometry's clean fold 0 has 28 test rows and is not
evidence.

**Per-fold models (2026-12-20, data-starved lower bound).**
`scripts/run_v2_fold_models_2mc2.sh` trained one separate 1.647M model per
fold on that fold's train/val only (batch 16), then calibrated on the fold
val and reported the fold test. Default / calibrated `bacc / false-valid /
label-1 recall`:

| family | fold 0 | fold 1 | fold 2 | fold 3 |
|---|---|---|---|---|
| probability | 0.9489/0.0912/0.667 -> 0.9648/0.0558/0.698 | 0.9252/0.0872/0.553 -> 0.9202/0.1225/0.408 | 0.9586/0.0737/0.571 -> 0.9679/0.0368/0.714 | 0.8887/0.2032/0.075 -> 0.8981/0.2014/0.000 |
| combinatorics | 0.9258/0.0715/0.256 -> 0.8796/0.0537/0.311 | 0.8810/0.1186/0.452 -> 0.8877/0.1838/0.212 | 0.9124/0.1357/0.697 -> 0.8450/0.1131/0.697 | — |
| geometry | 0.7308/0.5000/0.500 -> 1.0000/0.0000/1.000 | 0.9518/0.0964/0.000 -> 0.9548/0.0904/0.375 | 0.8815/0.2370/0.547 -> 0.9395/0.0957/1.000 | — |
| logic | 0.9335/0.1331/0.613 -> 0.8906/0.0543/0.938 | 0.9495/0.1009/0.207 -> 0.9322/0.0498/0.268 | — | — |

These models see only 1-2 training algorithms, so they are a starvation
lower bound, not a fair measure of the fold: on fold 0 they are clearly
worse than the pooled model (e.g. probability 0.9489 vs 0.9887,
combinatorics 0.9258 vs 0.9924, logic 0.9335 vs 0.9965). Calibration is
unstable on these tiny sets (it helps some folds and hurts others). A fair
per-fold comparison needs pooled training with that fold's algorithm
excluded, which is not run yet. Fold 0 of the pooled model remains the best
clean estimate.

**Fair pooled leave-one-algo-out (2026-12-21).**
`scripts/run_v2_fold_pooled_2mc2.sh` now trains the 1.647M model on the full
pooled v2 corpus with each fold's test *and* val algorithm removed from
train, then calibrates and evaluates on the clean fold directory (3 runs in
parallel). Default / calibrated `bacc / false-valid / label-1 recall`:

| family | fold 0 | fold 1 | fold 2 | fold 3 |
|---|---|---|---|---|
| probability | 0.989/0.019/0.948 -> 0.975/0.015/0.990 | 0.988/0.024/0.921 -> 0.953/0.012/0.882 | 0.995/0.011/0.857 -> 0.997/0.005/0.643 | 0.942/0.109/0.463 -> 0.946/0.091/0.525 |
| combinatorics | 0.992/0.007/1.000 -> 0.994/0.010/0.989 | 1.000/0.000/1.000 -> 1.000/0.000/0.606 | 0.972/0.000/0.985 -> unchanged | — |
| geometry | 1.000/0.000/1.000 (28 test rows) | 0.994/0.012/1.000 | 1.000/0.000/1.000 | — |
| logic | 0.997/0.007/0.988 -> 1.000/0.000/1.000 | 0.995/0.009/0.976 -> 0.999/0.001/1.000 | — | — |

With pooling restored, the four small families reach the same 0.94-1.00
bacc band as the large ones, confirming that the earlier 0.88-0.95 per-fold
numbers were data starvation, not a family-specific failure. Calibration is
still not uniformly safe: it helps logic and most probability folds but
cuts label-1 recall on probability fold 2 (0.857 -> 0.643) and
combinatorics fold 1 (1.000 -> 0.606), so calibrated thresholds must be
reported alongside defaults, not instead of them. Geometry fold 0 has 28
test rows and is not evidence; geometry fold 2 has one test algorithm.

**Warm restarts (2026-12-17, negative vs pooled).** Resuming the four
scratch `small` checkpoints (`--resume last.bin`, 20 additional epochs to
total 40, same seed/lr; best steps algebra 2680, calculus 1760,
linear_algebra 1209, number_theory 2030) improves every scratch model,
confirming undertraining, but none reaches the pooled baseline gates:

| family | scratch default bacc / fv / l1rec | warm-r2 default bacc / fv / l1rec | warm-r2 calibrated th; bacc / fv / l1rec | verdict |
|---|---|---|---|---|
| algebra | 0.9817 / 0.0366 / 0.8915 | 0.9918 / 0.0165 / 0.9245 | `0.48,0.40,0.78`; 0.9961 / 0.0079 / 0.9340 | fail l1rec margin |
| calculus | 0.9499 / 0.0967 / 0.6489 | 0.9618 / 0.0595 / 0.7908 | `0.54,0.18,0.72`; 0.9705 / 0.0209 / 0.8865 | fail (below pooled) |
| linear_algebra | 0.9212 / 0.1575 / 0.5256 | 0.9422 / 0.1155 / 0.7094 | `0.62,0.44,0.68`; 0.9651 / 0.0396 / 0.9145 | fail (below pooled) |
| number_theory | 0.9605 / 0.0637 / 0.8039 | 0.9742 / 0.0350 / 0.9216 | `0.62,0.10,0.68`; 0.9674 / 0.0127 / 0.9902 | fail (below pooled) |

Exports verify maxrel `1.512e-15`–`2.522e-15`; no warm-restart model is
promoted.

**Weight-only fine-tune from pooled-small (2026-12-17, tie/no gain).** The
new `train_create --init-from PATH` loads only weights and normalization
statistics into a fresh optimizer/step. Fine-tuning each family slice from
the pooled-small `best.bin` (`--lr 0.005`, 20 epochs) gives default results
equal to pooled-small and only threshold-level calibrated moves:
algebra `0.9957/0.0086/0.9575` (cal `0.9971/0.0057/0.9811`), calculus
`0.9930/0.0132/0.9681` (cal `0.9956/0.0081/0.9787`), linear_algebra
`0.9984/0.0032/0.9957` (cal unchanged), number_theory
`0.9996/0.0008/0.9902` (cal `1.0000/0.0000/0.9902`). Test ECE is
0.0111–0.0193 (slightly below pooled-small 0.0124–0.0202), but there is no
consistent discrimination gain and no new gate pass; record as a null
result and keep the pooled-small model as the simpler baseline. Exports
verify maxrel `1.878e-15`–`2.925e-15`.

### P3 — Decision head A/B and calibration (2026-12-17)

- Added `scripts/calibrate_creation_2mc2_pred.py`: tunes the three
  decision thresholds on the family **val** split only (coordinate
  descent maximizing balanced accuracy, then lowering false-valid and
  preserving label-1 recall), reports val/test default vs calibrated and
  probability reliability/ECE + clipped log-loss. `eval_creation_2mc2_pred.py`
  accepts `--bce` and `--thresholds`, and the 2MC1 pooled evaluator accepts
  `--bce`.
- Pooled-small val calibration (default -> calibrated test):
  algebra (`0.42,0.24,0.78`) `0.9957/0.0086/0.9575` ->
  `0.9986/0.0029/0.9623`, test ECE 0.0124;
  calculus (`0.50,0.50,0.68`) `0.9928/0.0137/0.9681` ->
  `0.9956/0.0081/0.9716`, ECE 0.0129;
  linear_algebra (`0.56,0.50,0.50`) unchanged `0.9984/0.0032/0.9957`,
  ECE 0.0202;
  number_theory (`0.50,0.50,0.68`) `0.9996/0.0008/0.9902` ->
  `1.0000/0.0000/0.9902`, ECE 0.0174. Calibration never harms pooled-small
  test metrics; it lowers false-valid for algebra/calculus/number_theory.
- Scratch small-family calibration improves bacc vs default — algebra
  0.9817 -> 0.9952, calculus 0.9499 -> 0.9673, linear_algebra 0.9212 ->
  0.9403, number_theory 0.9605 -> 0.9557 (l1rec 0.8039 -> 0.9265) — but all
  remain below pooled-small on at least bacc, false-valid or label-1 recall;
  none is promoted.
- Implemented `train_create --bce`: `lancius_bce_with_logits` over the
  three predicate targets with sigmoid folded into the exported graph
  (checkpoint stays raw logits). A/B on the pooled corpus with the same
  shape, seed, lr, batch and 20 epochs (best step 4176; export maxrel
  `1.452e-17`; stress 23/23 on all five slices):

| family | MSE default bacc/fv/l1rec | BCE default bacc/fv/l1rec | MSE calibrated | BCE calibrated | BCE test ECE (MSE) |
|---|---|---|---|---|---|
| algebra | 0.9957 / 0.0086 / 0.9575 | 0.9939 / 0.0122 / 0.9340 | 0.9986 / 0.0029 / 0.9623 | 0.9953 / 0.0057 / 0.9811 | 0.0085 (0.0124) |
| calculus | 0.9928 / 0.0137 / 0.9681 | 0.9882 / 0.0229 / 0.9043 | 0.9956 / 0.0081 / 0.9716 | 0.9945 / 0.0081 / 0.9716 | 0.0095 (0.0129) |
| linear_algebra | 0.9984 / 0.0032 / 0.9957 | 0.9937 / 0.0113 / 0.9658 | 0.9984 / 0.0032 / 0.9957 | 0.9978 / 0.0032 / 0.9872 | 0.0125 (0.0202) |
| number_theory | 0.9996 / 0.0008 / 0.9902 | 0.9982 / 0.0024 / 0.9804 | 1.0000 / 0.0000 / 0.9902 | 0.9941 / 0.0016 / 0.9804 | 0.0103 (0.0174) |

BCE gives better ECE (and similar log-loss) but loses bacc, false-valid and
label-1 recall to MSE at the same budget; BCE calibrated beats MSE
calibrated only on algebra label-1 recall while losing bacc/false-valid.
The A/B keeps MSE as the pooled baseline. Geometry remains the saturated
1.0/0/1.0 tie under both objectives.

### P4 — Shared trunk, family heads, distillation (only on P2/P3 evidence)

As in [`DESIGN.md`](DESIGN.md): one trunk plus small per-family heads keyed
by the family embedding, initialized/distilled from the pooled 2MC1 model.
`--init-from` plus per-family fine-tune is available as the simpler
weight-only warm-start baseline above, but a shared trunk/head trainer,
hard-negative mining, distillation or a seed ensemble is still not
implemented. **Rejection sampling / self-training requires a candidate
generator that proposes new claims; the fixed I7 corpus cannot supply that
by itself — specify the generator before promising this round.** Seed
ensembles (3–5) are compared with their best member; report the spread.

### P5 — Evaluation, stress, promotion

`scripts/eval_creation_2mc2_pred.py` (per-family contract report with
controls/per-algo worst cases, `--bce`/`--thresholds`),
`scripts/calibrate_creation_2mc2_pred.py` (val-only threshold calibration +
ECE/reliability) and `scripts/stress_creation_2mc2_pred.py` (23-check stress
battery including exported-graph masked invariance) are implemented and
were run on the pooled-small MSE and BCE baselines.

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

The former 2MC3 half-integer pilot is archived (gitignored) under
`creation/pilot_2mc3/` and its creation work now lives under
[`creation/`](creation/); 2MC3 itself has been re-scoped (2026-12-20) as
wild, on-the-fly creation (see [`../2MC3/README.md`](../2MC3/README.md)).
The rational `poly_vector_create` task uses exact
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
   one at a time, with logs; evaluate and stress each (done: scratch small
   negative; pooled-small passes gates on four large families; warm
   restarts and weight-only fine-tune recorded).
3. A/B the decision head (P3) on the pooled corpus (done: threshold
   calibration implemented; BCE improves ECE but not discrimination, so
   MSE stays the baseline).
4. Only then build the shared-trunk/family-head trainer (P4) and re-evaluate.
5. Update `../README.md` roster and `MATHEMATICS` status with evidence.

## Layout

```
generation_2/2MC/2MC2/
  README.md                            # this plan + status
  DESIGN.md                            # architecture proposal + implementation status
  EVAL_CONTRACT.md                     # frozen P0 report schema
  scripts/
    prepare_family_pred_corpus_2mc2.py # family slices + meta/L/A/S (works)
    prepare_family_pred_corpus_v2_2mc2.py # per-family algorithm-holdout regroup + pooled v2
    run_families.sh                    # fixed queue; DRY_RUN=1 supported
    eval_creation_2mc2_pred.py         # per-family contract evaluator (+--bce/--thresholds)
    calibrate_creation_2mc2_pred.py    # val-only threshold calibration + ECE
    stress_creation_2mc2_pred.py       # 23-check family stress/export battery
  creation/                            # folded former 2MC3 rational creation task
    README.md                          # task contract, splits, results
    scripts/                           # corpus, evaluator, stress, parity check
  corpus_family_<id>_<name>/           # gitignored; generated slices
  training_create_2mc2_<family>_small/ # gitignored; small-tier checkpoints
  training_create_2mc2_pooled_small/   # gitignored; pooled-small baseline
  training_create_2mc2_<family>_small_r2/   # gitignored; warm-restart runs
  training_create_2mc2_<family>_finetune/   # gitignored; --init-from runs
  training_create_2mc2_pooled_small_bce/    # gitignored; BCE A/B run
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
- 2026-12-17 (later): selected P2/P3 improvement tracks run:
  pooled-small `65->1024->1536->3` baseline passes fixed gates + 23/23
  stress on four large families (geometry saturated tie); warm restarts
  improve scratch but lose to pooled; `--init-from` fine-tune ties pooled;
  val calibration + ECE/reliability implemented; `--bce` A/B improves ECE
  but loses discrimination, so MSE remains; no downstream promotion.
- 2026-12-20: corpus v2 written by
  `prepare_family_pred_corpus_v2_2mc2.py` (per-family algorithm holdout,
  leave-one-algo-out folds for the 4 small families, deduped rows, pooled v2
  corpus). Retrained 1.647M and 29.66M pooled models on v2: the 1.6M is
  again competitive or better on most families, passes 23/23 stress on the
  four fixed-holdout families, and val calibration helps; non-zero folds
  need per-fold models before reporting.
