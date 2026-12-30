# 2MC2 - P0: evaluation contract (frozen 2026-12-17)

Status: **P0 frozen (2026-12-17)**. This file fixes what every family run must
report. `README.md` carries the staged plan and status; `DESIGN.md` is the
architecture proposal. The contract was frozen before the 2026-12-17 algebra
pilot; that pilot ran anyway without evaluation and is not a contract result.
Nothing is promoted without a complete report under this schema.

## Per-family report schema (identical to 2MC1)

Every family model reports, on algorithm-held-out test rows:

| Metric | Meaning |
|---|---|
| tier / params | shape and parameter count of the reported model |
| pred MSE | continuous error of the three predicate outputs |
| pred acc (53/57/61) | per-predicate accuracy at 0.5 |
| oracle agreement | created predicates agree with the exact checker |
| balanced acc | binary class-4-vs-rest balanced accuracy `0.5 * (TPR(label 4) + TNR(not label 4))`, exactly as computed by `eval_creation_2mc1.py` |
| false-valid | fraction of invalid rows judged valid |
| label-1 recall / created | producibility of the intermediate-wrong class |
| per-label recall + hist | the five class recalls and the count histogram |
| content-permuted bacc | control: content block permuted |
| content-zeroed bacc | control: content block zeroed |
| context-permuted bacc | control: context permuted |
| per-algo worst case | bacc / label-1 recall / false-valid per algorithm, n >= 100 |
| calibration (BCE runs) | reliability table + ECE; threshold chosen on val |
| export maxrel | exported graph vs checkpoint |

The per-algo worst-case table is mandatory (it surfaced
`algebra/partial_fractions` and `calculus/inflection_cubic` in 2MC1).

## Gate shape

- Track gates remain `../README.md` § Evaluation gates as targets.
- The absolute content-permutation <= 0.65 gate is **unreachable on the I7
  schema** (unmasked coords alone give 0.849); require **relative collapse**
  instead - drop >= 0.10 vs clean and <= the content-free prior - and report
  both numbers.
- Aggregate parity is weak because the 2MC1 pooled baseline is already 0.99
  bacc on evaluable families; the real promotion gates are the per-algo
  floors, false-valid and label-1 recall (see README P2).

## Baseline

The 2MC1 pooled predicate model (`2MC1/training_create_pred/best.bin`,
29,659,139 params, MSE on `[53,57,61]`, masked inputs) is the baseline for
every family: per-family test bacc 0.988-1.000, false-valid 0.000-0.024,
label-1 recall 0.887-1.000. Its label-1 producibility is real (936 created,
0.935 recall); the `0/13,287` figure belongs to the sparse ablation.

## Data reality (blocking, from the 2MC2 plan)

5 of 8 families have held-out test rows (geometry is thin: 1 test algo).
probability / combinatorics / logic have **no** test rows; 4 families have
<= 4 algos total, too few for a fixed algorithm holdout.

Consequence: the first runnable families are
algebra / calculus / linear_algebra / number_theory, each with the 2MC1
pooled model as its baseline.

Corpus v2 (2026-12-20, `scripts/prepare_family_pred_corpus_v2_2mc2.py`)
regroups the same rows into per-family algorithm-holdout splits, so
probability / combinatorics / geometry / logic now have leave-one-algo-out
folds and every family has an evaluable held-out test set. It is a re-split,
not new data: probability/combinatorics/geometry/logic still have <=4
algorithms and must be reported per fold, and geometry's clean fold 0 has
only 28 test rows. The pooled v2 corpus is `corpus_v2_pooled`; only models
retrained on v2 may be evaluated on v2 test (old-split models are
contaminated).

## Family split (pinned convention)

The I7 family coordinate is recorded at coord 58 (`I7_FAM_ID` order:
algebra=0, calculus=1, linear_algebra=2, number_theory=3, probability=4,
combinatorics=5, geometry=6, logic=7); `gen_data_i7.py` writes it and
`2MC1/scripts/prepare_corpus_2mc1.py` slices the pooled corpus with the same
order. The content generator (`gen_corpus_2mc1_content.py`) writes the same
id at coord 58 for every emitted overall and step row.

Fallback slices are now written by
`scripts/prepare_family_pred_corpus_2mc2.py --all` (family membership is
derived from `.A.bin` + `meta.json` `algo_families`, and the script asserts
the test algorithms do not appear in train/val). Each slice carries
`meta.json` with source hashes, counts, labels, algorithm lists and the
disjointness flag. These slices are **not corpus v2**: probability,
combinatorics and logic are skipped (no test rows), and geometry still has
one test algorithm. A regenerated per-family split / leave-one-algo-out
manifest is still P1 work.
