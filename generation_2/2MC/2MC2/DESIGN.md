# 2MC2 - Design: shared-trunk specialists for micromodel accuracy

Status: **proposed (2026-12-17), revised 2026-12-17**. This is the
architecture proposal; `README.md` is the canonical staged execution plan
and status. The P3 decision-head and calibration pieces have since been
implemented and A/B-tested; the shared-trunk/distillation pieces remain
proposed.

Implementation status (2026-12-17):

| Item | State |
|---|---|
| 1. Decision-aligned BCE head | **Implemented `train_create --bce`** (sigmoid folded into export; checkpoint raw logits) and A/B-tested against pooled-small MSE. BCE improved ECE but lost bacc/false-valid/label-1 recall; MSE kept as the baseline. |
| 2. Shared trunk + per-family heads | **Not implemented** (no trunk/head option in the trainer). Weight-only `--init-from` initialization/fine-tune was added and tied the pooled-small model with no consistent gain. |
| 3. Distill / self-train / hard negatives | **Not implemented**; self-training also needs a candidate generator |
| 4. Hard-negative mining | **Not implemented** |
| 5. Seed ensemble | **Not implemented** |
| 6. Calibration output | **Implemented** in `scripts/calibrate_creation_2mc2_pred.py` (val-only three-threshold tuning, reliability table + ECE/log-loss); also `--thresholds` in the evaluator. |

The 2026-12-17 `models_algebra` pilot used the old 29.66M MSE head on the
algebra slice, ran 5/20 epochs and was stopped; it is not a test of this
design. See README.md.

The micromodel genes are kept: small parameter budget, exact computation,
sparse I7 schema, predicate-only creation, masked inputs, augmented content
rows, every claim behind a gate.

## The accuracy problem

The pooled 2MC1 content model (`65 -> 4096 -> 7168 -> 3`, MSE, masked
inputs `53,57,61`) is already strong in aggregate: test balanced accuracy
0.993, oracle agreement 0.989, false-valid 0.015, and it creates label 1
936 times at 0.935 recall. The `0 of 13,287` label-1 figure belongs to the
**sparse-context** 30.1M ablation, not to the content/predicate model; a
conditional mean does cross the joint threshold once the content block and
row-local residuals are present. Accuracy in a micromodel therefore remains
a decision/calibration problem at the **margin**: aggregate accuracy is
saturated, while per-algorithm worst cases (e.g. `algebra/partial_fractions`
label-1 recall 0.50; `calculus/inflection_cubic` bacc 0.959), false-valid
and calibration are where a specialist can still win. The 2MC1 1.2M probe
also beat the 29.66M model on label-1 recall (0.977 vs 0.935), so parameter
count is not the lever by default.

## Modifications (in order of expected gain, after the README baselines)

1. **Decision-aligned head (A/B, not assumed).** Three logits,
   `lancius_bce_with_logits` (or pairwise margin on correct vs corrupted),
   sigmoid threshold calibrated on val. No MSE at the head. Compare against
   the P2 MSE baseline on the same splits and seeds; keep it only if it
   improves false-valid/calibration without losing label-1 recall or bacc.
   The five-class `corpus_content_masked` classifier path is an equivalent,
   cheaper A/B.
2. **Shared trunk, per-family heads.** One 65 -> H1 -> H2 trunk (the 2MC1
   shape) plus eight small heads keyed by a family embedding. This keeps the
   parameter budget micromodel-small while letting each family specialize;
   the pooled 2MC1 model becomes the trunk's initialization (distillation).
   Do this only after P2 baselines show whether right-sized per-family
   models already close the gap; 2MC1 already conditions on the family id,
   so the marginal gain is an empirical question.
3. **Distill, then self-train.** Start from the pooled 2MC1 teacher (soft
   targets on all rows), then accept checker-verified rows and add hard
   negatives (near-miss predicate flips, permuted content); retrain each
   round. **Gap:** the fixed I7 corpus cannot generate new candidate claims
   for rejection sampling by itself. A candidate generator (constructed
   from the exact checker/grammar) must exist before this round is
   promised; until then, "self-train" means only reweighting the existing
   rows with checker-verified hard negatives.
4. **Hard-negative mining.** For every accepted row, flip the predicate
   that was closest to the threshold. These are the rows that actually move
   bacc and false-valid. This part works on the existing rows with the exact
   checker and is the first implementable piece.
5. **Seed ensemble for accuracy.** Average 3-5 independently seeded models
   (cheap at this size). Report the ensemble and the per-seed spread; an
   ensemble that does not beat its best member is a negative result worth
   recording.
6. **Calibration as a first-class output.** Reliability table + ECE per
   family, and a threshold chosen on val, not 0.5 by default.

## What does NOT change

- The sparse I7 schema and the exact checker/oracle remain the truth.
- Masked inputs `53,57,61` (conditional 65 -> H1 -> H2 -> 3), physically
  sliced out of the export.
- Algorithm/instance-group-disjoint splits, permutation/zeroing controls,
  label-1 recall reported, per-algo worst cases.
- The v2 export verify gate (maxrel) before any checkpoint is used.

## Accuracy gates (per family, on top of P0)

| Gate | Target |
|---|---|
| per-algo worst case (n >= 100) | bacc >= 0.90; report label-1 recall |
| balanced acc | >= 2MC1 pooled on that family (aggregate is near-saturated; the per-algo floor is the real gate) |
| false-valid | <= 2MC1 pooled on that family |
| label-1 recall | > 2MC1 pooled on that family (where label-1 exists in test) |
| content-permuted bacc | relative drop >= 0.10 vs clean and <= content-free prior (both reported; absolute <= 0.65 is unreachable on I7) |
| mask / export | exact invariance; maxrel <= 1e-9 |
| ensemble | >= best single seed (report the spread) |

## First runnable family

The four large families with usable held-out test rows: algebra, calculus,
linear_algebra, number_theory. The corpus must have its family coordinate
convention and splits pinned first (README P1; the fallback slice is already
written for these four and geometry, but corpus v2 is still needed for
probability, combinatorics, logic and for a real geometry holdout).
