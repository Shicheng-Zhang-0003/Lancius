# 2MC2 - P0: evaluation contract (frozen before any training)

Status: **P0 in progress**. This file freezes what every family run must report.
Nothing trains until this contract is agreed, per the 2MC2 plan.

## Per-family report schema (identical to 2MC1)

Every family model reports, on algorithm-held-out test rows:

| Metric | Meaning |
|---|---|
| pred MSE | continuous error of the three predicate outputs |
| pred acc (53/57/61) | per-predicate accuracy at 0.5 |
| oracle agreement | created predicates agree with the exact checker |
| balanced acc | mean of per-class recall |
| false-valid | fraction of invalid rows judged valid |
| label-1 recall / created | producibility of the intermediate-wrong class |
| per-label recall + hist | the three class recalls and the count histogram |
| content-permuted bacc | control: content block permuted |
| content-zeroed bacc | control: content block zeroed |
| context-permuted bacc | control: context permuted |
| export maxrel | exported graph vs checkpoint |

## Gate shape

- Keep the 2MC track gates (`../README.md` § Evaluation gates) as targets.
- The absolute content-permutation <= 0.65 gate is **unreachable on the I7
  schema** (unmasked coords alone give 0.849); require **relative collapse**
  instead - drop >= 0.10 and <= the content-free prior - and report both
  numbers.
- Per-algo worst-case table is mandatory (it caught partial fractions in 2MC1).

## Data reality (blocking, from the 2MC2 plan)

5 of 8 families have held-out test rows (geometry is thin: 1 test algo).
probability / combinatorics / logic have **no** test rows; 4 families are too
small for a 30M model and too algo-poor for algorithm holdout.

Consequence: the first runnable family is one of
algebra / calculus / linear_algebra / number_theory, each with the 2MC1
pooled 29.66M model as its baseline.

## Family split (next concrete step)

The 2MC1 corpora are binary (`corpus.hdr` + `X.bin`/`Y.bin` per split). A
per-family split needs the family coordinate convention of the augmented row
(the I7 family coordinate is recorded as coord 58 on the sparse row; the
augmented content row is 65 features, so the splitter must be verified against
a known family before it is trusted). Until that is pinned down, no family
corpus is generated - a wrong split would silently train every "specialist"
on pooled data.
