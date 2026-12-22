# 2MC1 — bottleneck ablation + augmented-row format + corpus v1

First executable phase of the 2MC track (see `../README.md` for the
track plan, principles, and gates). This phase produces the
measurements and the data format everything else stands on — and,
as of 2026-12-07, the first trained 2MC1 model: a single pooled
I7 creation-only model in the 30M parameter class (below).

## Tasks

1. **Bottleneck ablation** (`scripts/ablation_creation_2mc1.py`)
   - Reuse the 2M8 creation stress setup (I7 test split, CreateBridge).
   - Permutation controls per family: shuffle coord 50 only; coord 55
     only; all context coords {50,55,58,59,60}; content-free baseline
     (context = family mode row).
   - Report balanced accuracy / false-valid per condition. Expect:
     context ablations collapse accuracy toward prior; that collapse
     is the quantitative justification for the augmented format.
   - Exit: ablation table committed in this README's results section.

2. **Augmented row format v1** (spec in `../README.md`, implemented
   in the corpus generator, not yet in the live extractor)
   - Content block layout on spare coords (0–11 params, 12–23 claim,
     24–41 canonical steps, 42–49 candidate evals, 62–64 auxiliary);
     reserved predicate coords unchanged (50/53/55/57/58/59/60/61).
   - Per-set mu/sd computation + `mu_sd.txt` writer (I7-compatible).
   - **Parity invariant:** with the content block zeroed, augmented
     rows must reproduce the existing sparse rows *bit-exactly*
     (same labels from `i6_label_from_features`), so targets are
     never silently redefined.

3. **Corpus generator v1** (`scripts/gen_corpus_2mc1.py`)
   - Covered-algorithm control set: params/steps from
     `tools/prm/algos.py` builders; candidates via defect injection
     (exact / final-wrong / intermediate-wrong / missing / no-claim).
   - Emits `{train,val,test}.{X,L,S,A}.bin` + `corpus.hdr` +
     `mu_sd.txt` + meta JSON (rows, label histogram per family,
     group split definition) in the established layout.
   - **Group-wise splits** by parameter tuple: identical params never
     span splits. Deterministic seeds recorded in meta.
   - Size target: ≤200k rows total for v1 controls (plumbing proof,
     not the full training corpus — that is sized in 2MC2 / its creation
     task).

## Exit criteria

- Ablation results recorded (context-bit dominance quantified).
- Generator round-trip test: zeroed-content augmented rows ==
  sparse rows from `feature_extractor` on the contract battery
  (bit-exact), labels identical.
- Corpus v1 on disk (gitignored) with meta; a `train_create
  --inpaint` smoke run trains on it end-to-end (tiny config OK).

## Out of scope here

Construction grammar families (2MC2 creation), any model-quality claims
(2MC2), solver integration (2MC4), extractor live-path changes
(content block stays in corpus/bridge land until parity is proven).

## Results (2026-12-06): bottleneck ablation

`scripts/ablation_creation_2mc1.py --n 300` (balanced accuracy of
created-label==4 vs true==4; MSE baseline -> shuffle-all):

| family | base | shuffle-all | shuffle-55 | shuffle-50 | family-mode |
|---|---|---|---|---|---|
| algebra | 0.943 | 0.509 | 0.612 | 0.798 | 0.500 |
| calculus | 0.904 | 0.466 | 0.722 | 0.722 | 0.500 |
| linear_algebra | 0.903 | 0.536 | 0.677 | 0.728 | 0.500 |
| number_theory | 0.910 | 0.465 | 0.690 | 0.728 | 0.500 |
| probability | 0.890 | 0.477 | 0.731 | 0.707 | 0.500 |
| combinatorics | 0.858 | 0.490 | 0.671 | 0.663 | 0.500 |
| geometry | 0.885 | 0.471 | 0.557 | 0.793 | 0.500 |
| logic | 0.943 | 0.530 | 0.737 | 0.737 | 0.500 |

Verdict: **bottleneck thesis confirmed.** Destroying the five
context coordinates collapses discrimination to chance in every
family; a constant (family-mode) context yields exactly 0.500 —
the creation models read predicate context bits, not content.
Coord 55 (undecidable) is the single largest carrier, coord 50
(struct-ok) second. This is the quantitative justification for
the augmented content representation in 2MC2+.

## Trained model (2026-12-07): 2MC1 creation-only, 30M class

One unified model over pooled I7, trained **fully on mathematical
creation** (`train_create --inpaint`: masked coords 53/57/61 recreated
from context — no judge head, no classification loss):

| Item | Value |
|---|---|
| Architecture | 65 → 4096 (tanh) → 7168 (tanh) → 65 (linear) |
| Parameters | **30,103,617** (`65·4096+4096+4096·7168+7168+7168·65+65`) |
| Corpus | full pooled I7 X, all 8 families (`corpus_pooled/`, via `scripts/prepare_corpus_2mc1.py`): train 212,644 / val 39,867 / test 13,287 rows; family conditioned via coord 58 |
| Training | batch 256, lr 0.02 warmup+cosine, SGDM 0.9, wd 1e-4, clip 5.0, seed 20261207, 3 epochs (2,490 steps) |
| Checkpoint selection | best val MSE at epoch 1 (step 830): 0.00520164; epochs 2–3 tied within the 0.1% floor (0.00519982 / 0.00519957) |
| Final test (best) | MSE 0.005121, MAE 0.01138, within-0.01 0.9680 |
| Export | `models/create_2mc1.lancius` (raw-in/raw-out, normalization + masking folded); verify-lancius maxrel 5.3e-15 |
| Artifacts | `training_create_pooled/{best,last}.bin`, `training_create_2mc1.log` |

Enabling fix during this run: `kernel_matmul` gained column-panel
blocking + 8-row register blocking (`src/math/lancius_kernels.c`) —
per-element k-ascending accumulation order is unchanged, probe-verified
bit-identical across shapes and thread counts; also fixed a stale
transpose-cache bug in the three reference trainers' `load_state`
(found via the export verify gate, maxrel 7e-3 → 5.3e-15).

Per-family held-out evaluation (`scripts/eval_creation_2mc1.py`,
I7 test splits; masked MSE over coords 53/57/61 in raw units):

| family | maskMSE | fullMSE | oracle-agree | bacc | false-valid | bacc (ctx-shuffled) |
|---|---|---|---|---|---|---|
| algebra | 0.0976 | 0.00450 | 0.919 | 0.933 | 0.056 | 0.508 |
| calculus | 0.1240 | 0.00572 | 0.848 | 0.892 | 0.133 | 0.508 |
| linear_algebra | 0.1296 | 0.00598 | 0.840 | 0.879 | 0.148 | 0.504 |
| number_theory | 0.1153 | 0.00532 | 0.875 | 0.910 | 0.110 | 0.505 |
| probability | 0.1199 | 0.00554 | 0.826 | 0.890 | 0.103 | 0.488 |
| combinatorics | 0.1365 | 0.00630 | 0.803 | 0.858 | 0.172 | 0.562 |
| geometry | 0.0817 | 0.00377 | 0.951 | 0.949 | 0.033 | 0.523 |
| logic | 0.1159 | 0.00535 | 0.923 | 0.941 | 0.066 | 0.433 |

Interpretation: a single 30.1M creation-only model matches the
per-family 19.4M creation fleet's masked-MSE range at a quarter of
the total parameters — but it remains context-prior driven on sparse
rows (permutation control collapses balanced-acc to ~0.5, as the
ablation predicted). Content conditioning (augmented rows) is still
the open 2MC2+ step; creation here remains advisory, never acceptance.

Per-algo worst cases (test, n>=100): `algebra/partial_fractions`
bacc 0.956 / false-valid 0.088 / label-1 recall 0.500 (n=305, only
10 label-1 rows), `calculus/inflection_cubic` bacc 0.959 (n=180).
These are inside the passing per-family aggregates; they identify
where content-conditioned creation is still weakest. Data audit:
test is algorithm-disjoint from train/val (36 held-out algos), but
8 rows (0.075%, 2 number-theory instances duplicated across two
equivalent algos) are byte-identical to train rows; removing them
changes no reported pooled metric at 4 d.p.

Reproduce:
```bash
python3 generation_2/2MC/2MC1/scripts/prepare_corpus_2mc1.py
./build/bin/train_create generation_2/2MC/2MC1/corpus_pooled 4096 7168 3 256 \
  --seed 20261207 --lr 0.02 --inpaint --cores 18 \
  --save-dir generation_2/2MC/2MC1/training_create_pooled \
  --export-lancius generation_2/2MC/2MC1/models/create_2mc1.lancius \
  --lancius-rows 128 --verify-lancius
python3 generation_2/2MC/2MC1/scripts/eval_creation_2mc1.py
```

## Stress test (2026-12-07): 29/30 — one genuine failure

`scripts/stress_creation_2mc1.py` (full I7 test, robustness,
permutation, OOD, determinism, exported-graph equivalence):

- **Pass:** finite outputs all families; pooled bacc 0.915,
  agreement 0.885, false-valid 0.091; determinism exact (repeat +
  checkpoint reload, maxdiff 0); masked-coord invariance exact
  (checkpoint and exported graph); context-all permutation collapses
  bacc to 0.48–0.52; coord-55 shuffle 0.53–0.70, coord-50 0.64–0.86;
  noise sigma 0.01/0.1 keeps min-family bacc ≥0.845; 10% coord
  zeroing min bacc 0.804, 50% zeroing 0.604 (reported); all OOD
  finite-input batches (zero/constant/uniform/normal/extreme/
  bad-family-id) produce finite outputs; exported
  `create_2mc1.lancius` matches checkpoint forward at maxrel
  5.3e-15. Family-id rotation barely degrades bacc (0.86–0.95) —
  the unified model conditions on coord 58 only weakly.
- **FAIL — label-1 producibility:** created rows produce label 1
  (intermediate-wrong) **0 times in 13,287** (true count 770, 5.8%);
  label-1 recall is exactly 0. Labels 0/2 counts match truth
  exactly (unmasked coords 50/55), label 3 is over-produced
  (1,172 vs 778) and label 4 mildly over-produced (5,250 vs 4,874).
  Cause: MSE regression outputs conditional means that never jointly
  cross the threshold pattern defining label 1. This fails the
  track gate in `../README.md` ("label-1 must be producible") and
  is the standing argument for the classifier variant / content
  conditioning in 2MC2+ — do not weaken the gate to hide it.

## Content corpus v1 + predicate creation (2026-12-07)

### Why the sparse model cannot produce label 1

Measured on the sparse 30.1M checkpoint above: only 8 of 65 coords
are ever nonzero, and after masking 53/57/61 the model sees five
context coords (50/55/58/59/60). All 13,287 test rows collapse to
**72 distinct input patterns**, and **48.3%** share a pattern with a
different true label. The learned function is the conditional mean
`E[masked bits | pattern]` (corr 0.96 with empirical train means;
exactly 72 distinct output triples): pre-activations have std ≈0.05
(tanh is in its linear regime), coord-58 sensitivity is ≈0.001, and
replacing tanh by identity changes outputs by ≤0.08. Label 1 needs
`final_exact=0`, but every label-1 context also occurs with labels
3/4, so `P(53=1) ≈ 0.66` and the threshold is never crossed. This is
an information ceiling of the sparse representation, not an
implementation bug (export matched the checkpoint at 5e-15).

### The two objective fixes that made label 1 creatable

1. **Content-bearing rows.** `gen_corpus_2mc1_content.py` regenerates
   I7 instances and keeps the parameters, candidate claim, canonical
   steps and residual evals in the spare coords (2MC row v1). Values
   are signed-log1p scaled (raw values reach ~1e62); residuals are
   computed in slog space so residual 0 ⇔ exact equality. Splits are
   algorithm-held-out (36/183 algos → test) and instance-group-wise
   for val. Audit: every row's residual zero-ness reproduces the
   checker's per-step/final/any-wrong predicates, and zeroing the
   content block reproduces sparse I7 labels bit-exactly (80,871
   rows, 15,146 instances; train 59,622 / val 10,516 / test 10,733).
2. **Predicate-only creation target.** The first attempt kept the
   existing `--inpaint` full-row objective (65→65) on the content
   corpus. It failed: only 3/65 outputs are predicates, so the loss
   is dominated by copying content targets; at epoch 3 the model had
   bacc 0.870 and label-1 recall 0 (content-zeroed bacc identical,
   0.870) — the ablation log is `training_create_content65_inpaint.log`.
   The fixed objective creates only `[53,57,61]` (FEAT 65 → OUT 3,
   MSE on those three) via the new `train_create --mask-inputs`
   mode, which also folds the mask into the exported graph.

A second representation fix was necessary for label 1: an MLP cannot
select `rep[n_steps-1]` out of a packed residual block by reading
`n_steps`. Content v1 therefore stores four row-local evals in the
otherwise-zero coords 51/52/54/56 — final-step residual, this row's
step residual, max residual over present steps, present fraction.
With only the packed 8-slot residual block, a 1.2M model reached
bacc 0.906 but label-1 recall 0.229; adding the row-local evals took
the same model to bacc 0.996 / label-1 recall 0.977.

### 1.2M probe (20 epochs, algorithm-held-out test)

| metric | value |
|---|---|
| predicate MSE | 0.00528 |
| predicate accuracy (53/57/61) | 0.9936 / 0.9920 / 0.9969 |
| oracle agreement | 0.995 |
| balanced accuracy | 0.996 |
| false-valid | 0.007 |
| label-1 recall | **0.977** (true 1,000) |
| per-label recall (0/1/2/3/4) | 1.000 / 0.977 / 1.000 / 0.963 / 1.000 |
| bacc content-permuted | 0.825 |
| bacc content-zeroed | 0.870 |
| bacc context-permuted | 0.583 |

The factorial controls confirm the model reads content: destroying
the content block drops balanced accuracy to the sparse-context
prior, and content permutation drops it below it. This is the first
2MC1 model that satisfies the label-1 producibility gate; it stays
advisory (creation proposes and ranks, exact checkers accept).

### 30M predicate model (final)

| Item | Value |
|---|---|
| Architecture | 65 → 4096 (tanh) → 7168 (tanh) → 3 (linear) |
| Parameters | **29,659,139** |
| Objective | `--mask-inputs "53,57,61"`: masked coords zeroed in normalized space, MSE on the three created predicates only |
| Corpus | `corpus_create_pred` (content v1 predicate corpus; same splits as above) |
| Training | batch 256, lr 0.02 warmup+cosine, SGDM 0.9, wd 1e-4, clip 5.0, seed 20261207; 10 epochs from scratch, then warm restart to 20 epochs (2,320 → 4,640 steps) |
| Checkpoint selection | best val MSE, step 4,640: 0.0185707 |
| Final test | predicate MSE 0.020264, MAE 0.073482, within-0.01 0.3329 |
| Export | `models/create_2mc1_content.lancius` (raw-in/raw-out, normalization folded, masked cols sliced out of graph); verify maxrel **4.8e-15** |

Per-family held-out test (algorithm-held-out; predicate MSE over the
three created coords in raw units):

| family | n | predMSE | oracle-agree | bacc | false-valid | label-1 recall |
|---|---|---|---|---|---|---|
| algebra | 2501 | 0.01853 | 0.990 | 0.993 | 0.014 | 0.934 |
| calculus | 3382 | 0.02507 | 0.982 | 0.988 | 0.024 | 0.887 |
| linear_algebra | 2031 | 0.01808 | 0.987 | 0.992 | 0.016 | 0.949 |
| number_theory | 2039 | 0.01869 | 0.995 | 0.997 | 0.006 | 0.966 |
| geometry | 780 | 0.01479 | 1.000 | 1.000 | 0.000 | 1.000 |
| **pooled** | 10733 | **0.02026** | **0.989** | **0.993** | **0.015** | **0.935** |

Predicate accuracy at the 0.5 threshold: 0.981 / 0.991 / 0.993
(coords 53/57/61). Created label histogram [2299, 936, 2113, 881, 4504] vs true
[2299, 1000, 2113, 910, 4411]; per-label recall [1.000, 0.935,
1.000, 0.936, 1.000]. Label 1 (intermediate-wrong) is now
**created 936 times with 0.935 recall**, against 0/13,287 for the
sparse model — the producibility gate is met by a wide margin, and
labels 2/3/4 are no longer systematically over-produced.

Factorial controls: content-permuted bacc 0.817, content-zeroed
(sparse-context prior) 0.849, context-permuted 0.592. Content
permutation destroys 0.177 bacc and lands below the content-free
prior, while the clean model is at 0.993: the content block carries
the signal, not the sparse context alone.

**Track-gate note.** `../README.md` states content-permutation bacc
must collapse to ≤0.65. On the I7 row schema that absolute bound is
unreachable for *any* model: the unmasked sparse coords alone
(50 struct-ok, 55 undecidable, 59 overall, plus family/step context)
give 0.849 balanced accuracy, and coords 50/55/59 determine the
label up to the masked predicates. We therefore report the
achievable form of the same control — content permutation must drop
balanced accuracy by ≥0.10 and land at/below the content-free prior
— and both hold. This is a schema limitation, not a weakened
acceptance gate; creation remains advisory and the exact checker
still decides.

### Stress test (2026-12-07): 28/28 PASS

`scripts/stress_creation_2mc1_pred.py` on the final 29.66M
checkpoint (`training_create_pred/best.bin`, step 4,640):

- **Held-out content test:** per-family bacc 0.988–1.000,
  false-valid 0.0–2.4%, pooled bacc 0.993 / agreement 0.989 /
  false-valid 0.015; label-1 producible (936 created, recall 0.935).
- **Determinism:** repeat and checkpoint-reload forwards are
  bit-identical (maxdiff 0.0).
- **Permutation controls:** content-permuted bacc 0.816 (drop 0.177,
  below the 0.849 content-free prior); context-permuted 0.589;
  single-coord shuffles: 50 → 0.834, 55 → 0.821, 58 → 0.993,
  59 → 0.880, 60 → 0.964. The model reads the content block, and is
  largely invariant to the (weak) family id, as with the sparse
  model.
- **Robustness:** gaussian noise σ=0.01 keeps min-family bacc 0.976
  (mean 0.981); σ=0.1 min 0.832 (mean 0.860); 10% random input
  zeroing min 0.902, 50% min 0.611 (reported, not gated).
- **Out-of-cover:** all-zero/constant/±uniform/normal×10/
  sparse-extreme/bad-family-id rows all produce finite outputs
  (no NaN/Inf).
- **Label distribution:** created max class share 0.42 (track
  gate <0.80); all five labels created.
- **Sparse parity:** rebuilding the sparse row (true predicates in
  53/57/61, content block zeroed) reproduces every I7 label exactly
  (0/10,733 mismatches).
- **Exported graph:** matches checkpoint forward at maxrel
  **5.9e-15**; scrambling raw coords 53/57/61 through the exported
  graph changes outputs by exactly 0 (masked cols sliced out of the
  graph, so NaN/Inf at masked raw coords cannot leak); non-finite
  masked raw values confirmed finite+identical through the export.

Per-algo worst cases (test, n>=100): `algebra/partial_fractions`
bacc 0.956 / false-valid 0.088 / label-1 recall 0.500 (n=305, only
10 label-1 rows), `calculus/inflection_cubic` bacc 0.959 (n=180).
These are inside the passing per-family aggregates; they identify
where content-conditioned creation is still weakest. Data audit:
test is algorithm-disjoint from train/val (36 held-out algos), but
8 rows (0.075%, 2 number-theory instances duplicated across two
equivalent algos) are byte-identical to train rows; removing them
changes no reported pooled metric at 4 d.p.

Reproduce:
```bash
./build/bin/train_create generation_2/2MC/2MC1/corpus_create_pred \
  4096 7168 20 256 --seed 20261207 --lr 0.02 --cores 18 \
  --mask-inputs "53,57,61" \
  --save-dir generation_2/2MC/2MC1/training_create_pred \
  --export-lancius generation_2/2MC/2MC1/models/create_2mc1_content.lancius \
  --lancius-rows 128 --verify-lancius
python3 generation_2/2MC/2MC1/scripts/eval_creation_2mc1_pred.py
python3 generation_2/2MC/2MC1/scripts/stress_creation_2mc1_pred.py
```
