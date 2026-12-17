# 2MC2 — per-family creation models on the full I7 set (PLANNING ONLY)

Status: **P0 in progress (2026-12-17).** The evaluation contract is frozen
in [`EVAL_CONTRACT.md`](EVAL_CONTRACT.md); no family has trained yet and no
corpus has been regenerated. The first runnable family (algebra, calculus,
linear_algebra or number_theory) is blocked on pinning the family coordinate
convention of the augmented row before any split is trusted.

This phase follows the user's direction for 2MC2: train the full I7 set as
**one creation model per branch of math** (one per I7 family). It refines the
2MC1 result (one pooled content-predicate model) into per-family specialists.

> Roster note: `../README.md` currently lists 2MC2 as "construction grammar".
> Direction confirmed (2026-12-08): **2MC2 = per-family full-I7 creation models**
> (this plan). Construction grammar is deferred to a later 2MC phase.

## Objective

For each I7 family, train a content-conditioned creation model that recreates
the three masked derivation predicates:

- `53` `final_exact`
- `57` `any_wrong`
- `61` `local_exact`

from an augmented content row, using the 2MC1 contract that already passed the
label-1 gate. The model is a **ranker/advisory signal**; the exact checker/oracle
decides acceptance.

Success means, per family (where evaluable): label-1 producible, balanced
accuracy/high agreement, low false-valid, and content-permutation collapse
relative to the content-free prior — matching or improving on the pooled 2MC1
baseline without regressing the gate.

## What 2MC1 proved (carry forward)

- Sparse rows cannot produce label 1 (context-only, 72 patterns, conditional-mean
  collapse). Content rows + predicate-only objective can.
- Use `--mask-inputs "53,57,61"` (conditional 65→H1→H2→3), not full-row inpaint.
- Export must physically slice masked input columns (NaN/Inf-safe). Verify export
  with maxrel gate.
- Row-local residual/eval coords (`51/52/54/56`) are required; an MLP cannot
  index the packed step block by `n_steps`.
- Splits must be algorithm/instance-group disjoint; report permutation/zeroing
  controls and label-1 recall.

## Data reality (blocking constraint)

Current `2MC1/corpus_content` / `corpus_create_pred` (80,871 rows, 183 algos,
algo-held-out, seed 20261207):

| family | train rows | val rows | test rows | test algos | total algos |
|---|---:|---:|---:|---:|---:|
| algebra | 17323 | 3115 | 2501 | 9 | 49 |
| calculus | 11351 | 1844 | 3382 | 9 | 41 |
| linear_algebra | 8183 | 1521 | 2031 | 8 | 36 |
| number_theory | 14863 | 2621 | 2039 | 9 | 45 |
| probability | 3089 | 578 | 0 | 0 | 4 |
| combinatorics | 2394 | 441 | 0 | 0 | 3 |
| geometry | 266 | 21 | 780 | 1 | 3 |
| logic | 2153 | 375 | 0 | 0 | 2 |

Facts:
- 5 families have usable held-out test rows (algebra/calculus/linear_algebra/
  number_theory/geometry, though geometry is thin: 1 test algo, 21 val rows).
- 3 families have no test rows (probability/combinatorics/logic).
- 4 families are too small for a 30M model and too algo-poor for algorithm
  holdout (2–4 algos total).
- 8-row byte-identical cross-algo duplicate leak exists in current corpus
  (number_theory, 0.075%, no measured metric impact) — fix in v2 generation.

## Plan (no execution yet)

### P0 — Freeze evaluation contract (before any training)

- Define per-family report schema identical to 2MC1:
  pred MSE, pred acc (53/57/61), oracle agreement, balanced acc, false-valid,
  label-1 recall/created count, per-label recall, hist, content-permuted bacc,
  content-zeroed bacc, context-permuted bacc, export maxrel.
- Keep the 2MC track gates as targets, with the already-documented schema note:
  absolute content-permutation <=0.65 is unreachable on I7; require relative
  collapse (drop >=0.10 and <= content-free prior) and report both.
- Add per-algo worst-case table (caught partial_fractions in 2MC1).
- Record the 2MC1 pooled 29.66M model as the baseline for every family.

### P1 — Corpus v2 (per-family, evaluable splits)

Build **one prepared predicate corpus per family** under
`generation_2/2MC/2MC2/corpus_<family>_pred/` (gitignored), produced from a
content source that gives every family a real holdout.

Preferred strategy:
1. Regenerate content rows with `gen_corpus_2mc1_content.py` logic extended to
   emit **per-family algorithm-holdout splits** (or a deterministic per-family
   split manifest): for each family, hold out >=1 algorithm for test when
   possible, else use leave-one-algo-out / grouped k-fold by algo.
2. For families with <4 algos (logic=2, combinatorics=3, geometry=3,
   probability=4): use **leave-one-algo-out folds** (or a single LOO test fold)
   and report per-fold; do not claim a single fixed holdout where none exists.
3. Deduplicate byte-identical rows across algos before splitting; log duplicates.
4. Emit standard corpus layout (`train/val/test.{X,Y}.bin`, `corpus.hdr`,
   `mu_sd.txt`/meta as needed) plus `test.L.bin`/family meta pointer.
5. Audit per family: residual zero-ness == checker predicates; zero-content rows
   reproduce sparse labels; no param/row leak across splits; label-1 present in
   test where family has label-1 rows.

Fallback (only if regeneration is blocked): slice the existing
`corpus_create_pred` by family for the 5 families with test rows and mark
probability/combinatorics/logic as "train-only / no held-out test" until v2.

### P2 — Model sizing policy (per branch)

Do not force 30M onto tiny families. Use one policy, recorded per model:

| tier | families | default shape (initial) | rationale |
|---|---|---|---|
| large | algebra, calculus, linear_algebra, number_theory | 65→4096→7168→3 (~29.7M, 2MC1-proven) | enough data, direct comparison to pooled |
| medium | probability | 65→1024→1536→3 (~1.6M) or 65→2048→3072→3 (~6.4M) | small (3k train) but has 4 algos; pick by val + bacc |
| small | combinatorics, geometry, logic | 65→256→256→3 (~0.07M) to 65→512→768→3 (~0.4M) | <2.5k train; avoid memorization; LOO eval |

Rules:
- Same objective for all: `--mask-inputs "53,57,61"`, MSE on 3 predicates.
- Same export contract: normalization folded, mask sliced, verify-lancius.
- If a small family overfits (val rises while train falls) or collapses, shrink.
- Large-family models may be compared at 1.2M/6.4M/29.7M only if needed; default
  is 29.7M for parity with 2MC1.

### P3 — Training plan (commands to run later; NOT RUN NOW)

For each prepared family corpus:

```bash
# example (large family) — DO NOT RUN DURING PLANNING
./build/bin/train_create generation_2/2MC/2MC2/corpus_algebra_pred \
  4096 7168 20 256 --seed 20261208 --lr 0.02 --cores 18 \
  --mask-inputs "53,57,61" \
  --save-dir generation_2/2MC/2MC2/training_create_algebra \
  --export-lancius generation_2/2MC/2MC2/models/create_2mc2_algebra.lancius \
  --lancius-rows 128 --verify-lancius
```

Training protocol:
- Deterministic seed recorded per family.
- `--save-dir` per family (never shared).
- Keep best by val MSE (existing trainer behavior); log full epoch curve.
- For tiny families, reduce batch size if it exceeds split size; keep epochs
  small and rely on val selection.
- Resume only intentionally; auto-resume is trainer behavior so use fresh
  save-dir for clean runs.
- Do not start any command until corpus v2 audits pass.

### P4 — Evaluation and stress (per family)

Add scripts (plan):
- `scripts/prepare_family_pred_corpus_2mc2.py` — slice/build per-family pred corpus.
- `scripts/eval_creation_2mc2_pred.py` — per-family eval + pooled summary table.
- `scripts/stress_creation_2mc2_pred.py` — reuse 2MC1 predicate stress battery,
  parameterized by family/corpus/checkpoint/export.

Per-family stress minimum:
- finite metrics, bacc/false-valid gates, label-1 producible (where label-1
  exists in test).
- determinism + reload.
- content permutation / content zero / context permutation controls.
- noise 0.01/0.1, zeroing 10/50%.
- OOD finite outputs.
- label distribution no collapse.
- sparse parity (content zeroed + true predicates => exact sparse label).
- export == checkpoint maxrel <= 1e-9; masked raw coords scrambled => identical;
  NaN/Inf masked raw coords => finite identical.

### P5 — Reporting / decision

Produce `2MC2/README.md` results table with one row per family:

| family | tier | params | test n | bacc | agree | false-valid | label-1 recall | content-drop | prior | export maxrel | verdict |

Decision rules:
- Promote a per-family model only if it passes the same gate as 2MC1 and is not
  worse than pooled on its own family by a material margin (define margin before
  training: e.g. bacc -0.02 or false-valid +0.01).
- Keep pooled 2MC1 as fallback where per-family data is too thin.
- If small-family LOO is unstable, do not claim promotion; record as data-limited.

## Layout

```
generation_2/2MC/2MC2/
  README.md                      # this plan (and later results)
  scripts/
    prepare_family_pred_corpus_2mc2.py   # planned
    eval_creation_2mc2_pred.py            # planned
    stress_creation_2mc2_pred.py          # planned
  corpus_<family>_pred/          # gitignored, generated later
  training_create_<family>/      # gitignored, generated later
  models/                        # gitignored, generated later
  *.log                          # training logs tracked when runs happen
```

## Risks / open decisions

- **Test coverage gap:** current content corpus gives 0 test rows to
  probability/combinatorics/logic and only 1 geometry test algo. This must be
  fixed by per-family splitting/regeneration before claiming per-family results.
- **Small-family overfit:** 2–4 algos / <3k rows cannot support 30M params.
- **Roster mismatch (resolved):** 2MC2 is per-family full-I7 models; construction
  grammar is deferred to a later phase. Update `../README.md` roster when 2MC2 lands.
- **Duplicate rows:** 8 known cross-algo identical rows in current content
  corpus; dedup in v2.
- **Compute:** 5 large 30M runs are feasible sequentially (2MC1 took ~5h for 20
  epochs on 18 cores) but should be run one at a time with logs/checks.
- **Acceptance:** creation remains advisory; no solver acceptance path changes in
  2MC2.

## Execution order (when authorized)

1. Confirm scope/name (per-family full-I7 = 2MC2).
2. Implement corpus v2 per-family split + audits.
3. Prepare the 5 large-family corpora first; run LOO/small-family plan second.
4. Train/eval/stress large families one by one.
5. Handle small families with right-sized models.
6. Update `generation_2/2MC/README.md` roster + MATHEMATICS status with evidence.

**No training has been started.**
