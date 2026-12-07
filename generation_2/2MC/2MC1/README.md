# 2MC1 — bottleneck ablation + augmented-row format + corpus v1

First executable phase of the 2MC track (see `../README.md` for the
track plan, principles, and gates). No new models are trained here;
this phase produces the measurements and the data format everything
else stands on.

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
     not the full training corpus — that is sized in 2MC3).

## Exit criteria

- Ablation results recorded (context-bit dominance quantified).
- Generator round-trip test: zeroed-content augmented rows ==
  sparse rows from `feature_extractor` on the contract battery
  (bit-exact), labels identical.
- Corpus v1 on disk (gitignored) with meta; a `train_create
  --inpaint` smoke run trains on it end-to-end (tiny config OK).

## Out of scope here

Construction grammar families (2MC2), any model-quality claims
(2MC3), solver integration (2MC4), extractor live-path changes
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
