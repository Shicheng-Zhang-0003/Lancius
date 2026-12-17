# 2MC2 - Design: shared-trunk specialists for micromodel accuracy

Status: **proposed (2026-12-17)**, supersedes the "one full model per family"
sketch where they differ. The micromodel genes are kept: small parameter
budget, exact computation, sparse I7 schema, predicate-only creation, masked
inputs, augmented content rows, every claim behind a gate.

## The accuracy problem in one line

2MC1's predicate head regresses with MSE; a conditional mean cannot cross a
joint threshold, so the label-1 class was never created (0 of 13,287 in the
30.1M ablation). Accuracy in a micromodel is a *decision* problem, so the
objective, the head and the data must all be decision-shaped.

## Modifications (in order of expected gain)

1. **Decision-aligned head.** Three logits, `lancius_bce_with_logits` (or
   pairwise margin on correct vs corrupted), sigmoid threshold calibrated on
   val. No MSE at the head.
2. **Shared trunk, per-family heads.** One 65 -> H1 -> H2 trunk (the 2MC1
   shape) plus eight small heads keyed by a family embedding. This keeps the
   parameter budget micromodel-small while letting each family specialize;
   the pooled 2MC1 model becomes the trunk's initialization (distillation).
3. **Distill, then self-train.** Start from the pooled 2MC1 teacher
   (soft targets on all rows), then run rejection sampling with the exact
   checker: accept verified rows, add hard negatives (near-miss predicates,
   permuted content), retrain. Each round tightens the corpus.
4. **Hard-negative mining.** For every accepted row, flip the predicate that
   was closest to the threshold. These are the rows that actually move bacc
   and false-valid.
3b. **Feature discipline.** Keep the augmented content row and the row-local
   residual/eval coords (51/52/54/56); the MLP cannot index the packed step
   block without them.
5. **Seed ensemble for accuracy.** Average 3-5 independently seeded
   micromodels (cheap at this size). Report the ensemble and the per-seed
   spread; an ensemble that does not beat its best member is a negative result
   worth recording.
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
| pred acc (53/57/61) | >= 2MC1 pooled baseline per family |
| balanced acc | >= 2MC1 pooled baseline |
| false-valid | <= 2MC1 pooled baseline |
| label-1 recall | strictly greater than the 2MC1 baseline |
| content-permuted bacc | drop >= 0.10 vs clean |
| ensemble | >= best single seed (report the spread) |

## First runnable family

algebra, calculus, linear_algebra or number_theory (the four with usable
held-out test rows). The family split still needs the family-coordinate
convention pinned down first (see `EVAL_CONTRACT.md`).
