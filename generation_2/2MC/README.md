# 2MC — 2-Math-Creation track

**2MC** is the creation-first track of generation 2. Where 2M1–2M8
built verification machinery (feature contract, judge clones, forced
FDE cycles) with creation as an advisory side-signal, 2MC's product
is the **creation model itself**: a model that *creates* mathematical
content — candidate answers, constructions, objects satisfying stated
constraints — and is trained, evaluated, and gated as a creator.

Verification does not disappear; its role inverts. Exact contracts
(checkers, the frozen 2M5 judge ensemble) are the acceptance oracle
that labels training data and gates outputs. The models being
trained here are the ones that must generate the candidates.

## Why a new track (the measured bottleneck)

The 2M5 creation models (inpainting MLPs, `65→4096→4608→65`, trained
by `train_create --inpaint`) recreate masked answer predicates
(53 final-exact, 57 any-wrong, 61 local-exact) from the remaining
sparse-row context. Measured in 2M8 (`stress_creation_alus_2m8.py`,
n=3,388): masked MSE 0.08–0.14, oracle agreement 0.80–0.92,
balanced accuracy 0.907 for created-label==4 vs true==4.

Those numbers are largely an artefact of two context bits:
$I(\text{label}; \text{context})$ is carried almost entirely by
coord 50 (struct-ok) and coord 55 (undecidable) — the sparse schema
discards problem parameters and candidate content, so the creation
model conditions on ~5 bits and learns a family-level prior. Symptoms
in live use (2M8 transcript, 2026-12-06):

- identical `create_mse=0.4030, oracle=2` on every out-of-cover turn
  (constant missing-row context ⇒ constant output);
- MSE separation inverted (correct rows recreate *worse*,
  MSE ≈0.16–0.18 vs ≈0.05–0.10) — hard 0/1 targets vs soft outputs;
- a wrong construction (`<t-5, 1>` for "zeroes at t=5") is
  indistinguishable from a right one (`<t-5, t²-25>`): the
  information channel between candidate content and creation
  judgement does not exist in the current representation.

**2MC thesis:** creation models become useful exactly when their
inputs carry content and their targets are exactness predicates
defined by checkers over that content. Representation first,
training second, integration third.

## Principles

1. **Content conditioning is mandatory.** Every creation input row
   carries problem parameters, the candidate claim, and step/eval
   values. Any evaluation must include a content-permutation control
   (shuffle content coords ⇒ performance must collapse to prior);
   a model that survives permutation is not using content and fails
   the gate regardless of headline accuracy.
2. **Exactness defines labels.** Training targets are the existing
   predicate semantics (5-class I6 labels: 0 no-claim, 1
   intermediate-wrong, 2 undecidable, 3 final-wrong, 4 exact),
   computed by exact checkers — never by another model.
3. **Creation proposes and ranks; it does not accept.** Acceptance
   stays with the exact contract / frozen judge. Creation's
   false-valid rate (1.3–17% per family today) disqualifies it as an
   acceptor; its job is candidate generation, ranking inside
   generative cycles, and revision guidance.
4. **Fail closed outside the grammar.** Parsers and checkers decline
   (unverifiable row) rather than guess — unchanged contract.
5. **Reuse the audited machinery.** `train_create` (--inpaint),
   corpus bin format, per-set mu/sd, bridge pattern, stress-harness
   pattern, Python↔C feature parity with equivalence batteries.
   New work lands C-first for hot paths per `docs/PYTHON_PHASEOUT.md`.

## Representation: augmented rows (2MC row v1)

Targets are unchanged: coords **53, 57, 61** masked in training,
recreated at inference. Reserved context coords keep their sparse
meanings: **50** struct-ok, **55** undecidable, **58** family-id,
**59** overall-row, **60** local-final. The ~57 identically-zero
sparse coords become the content block:

| Coords | Block | Contents |
|---|---|---|
| 0–11 | problem params | Rational parameters of the instance (per-family layout table; e.g. polynomial coefficients $a_i,b_i,c_i$), z-scored |
| 12–23 | claim features | Claimed final value; parsed candidate-object coefficients (for constructions); counts |
| 24–41 | canonical steps | Expected step values from the exact checker (pad 0) |
| 42–49 | candidate evals | Evaluations at prescribed points ($p_i(t_0)$ residuals), distinctness indicators, per-component satisfaction flags |
| 62–64 | auxiliary | $n_\text{steps}$, $n_\text{components}$, prescribed value $t_0$ (scaled) |

Normalization: mu/sd computed *per 2MC corpus set* (not the sparse
I7 pinned values); zero-variance padding coords get sd floor 1.
Every corpus ships its own `mu_sd.txt`; bridges denormalize creation
inputs with the set's statistics.

## Training data

- **Covered algos (control set):** the existing 20 base algorithms
  via `tools/prm/algos.py` builders; candidates by defect injection
  (exact / final-wrong / intermediate-wrong / missing / no-claim),
  the same generator pattern as the judge corpora. Purpose: prove
  the format + training pipeline before new grammar.
- **Construction grammar families (the point):**
  - polynomial-vector solve (`poly_vector_zero`, landed in 2M8) and
    create (`poly_vector_create`: parsed factored/expanded candidate
    components evaluated at prescribed $t_0$, distinctness steps);
  - prescribed-root/value constructions in factored form;
  - further grammars only via exact checkers (systems, inequalities)
    as later phases justify.
- **Labels:** exact checkers only. SPLITS ARE GROUP-WISE by instance
  parameters (and, for grammar families, by phrasing template) — no
  parameter set appears in two splits.
- **Budgets:** start ≤200k rows/family-slot total (~0.5 GB at
  65×float64/row across 8 families — watch disk; subsample covered
  controls if needed). Report rows/labels per family in corpus meta.

## Models & training

- **Regression inpaint (primary):** existing creation architecture
  per family (`65→4096→4608→65`, ~19.4M), `train_create --inpaint`,
  masked-coord MSE loss. Known pathology to watch: class-conditional
  MSE inversion — gate on label metrics, not MSE.
- **Classifier variant (compare in 2MC2 P3 A/B):** same trunk, 5-class
  softmax head predicting the I6 label from the masked row —
  directly optimizes the discrimination metrics. Pick per-family by
  held-out balanced accuracy / false-valid, not by preference.
- Inference uses: (a) consistency label in FDE revision prompts;
  (b) multi-mask ensembling (mask subsets of {53,57,61}, average
  created distributions → uncertainty); (c) candidate ranking in
  generative cycles; (d) pattern hints via graph3d decode. Never
  acceptance.
- Optimizer: SGDM via the audited lib initially; AdamW adoption is
  an open decision inherited from the 2M5 track (lib exists,
  trainers unwired) — decide in 2MC2 with an A/B on one family.

## Evaluation gates (every phase, reported per family)

| Gate | Threshold / requirement |
|---|---|
| Content-permutation control | balanced-acc collapses to ≤0.65 when content coords shuffled |
| Held-out discrimination | balanced-acc ≥0.95 (creation-as-ranker) |
| False-valid rate | ≤2% on held-out constructions |
| Masked-input invariance | exact (0.0) under masked-coord scrambling |
| Label distribution | no collapse (max class share <0.80); label-1 must be producible where the class exists |
| Phrasing robustness | battery incl. `<0,0>`-preamble and reordered phrasings from live transcripts |
| C↔Python parity | bit-exact rows (feature equivalence battery) for every extractor change |

## Phase roster

| Phase | Deliverable | Exit gate |
|---|---|---|
| **2MC1** | Bottleneck ablation report; augmented-row format spec + corpus generator v1 (covered algos as controls); per-set mu/sd tooling; **creation-only 30.1M pooled-I7 model trained 2026-12-07** (masked MSE 0.082–0.137/family — see `2MC1/README.md`) | Ablation confirms context-bit dominance; generator reproduces sparse targets bit-exactly when content block zeroed |
| **2MC2** | Specialist creation models under the micromodel budget (see `2MC2/README.md`): P0 contract, per-family corpus slices, right-sized MSE baselines, then decision-head and shared-trunk/family-head A/B; plus the folded `poly_vector_create` rational content-creation task under `2MC2/creation/` (former 2MC3 pilot absorbed here) | P0 frozen; per-family baselines on the evaluable families beat pooled on per-algo / false-valid / label-1 gates; no claim without eval/stress/export; creation task reports pure-model vs decoder-enabled exact-checker acceptance separately |
| **2MC3** | Wild, on-the-fly creation (see `2MC3/README.md`): construct *novel* witnesses for unseen prompts with the exact checker as the only oracle, measure unique-witness coverage, diversity and search cost | Wild exact acceptance + >=2 distinct witnesses on half of solvable prompts; zero false accepts; fail-closed on unsupported prompts |
| **2MC4** | FDE integration in a 2M8-lineage solver: creation-ranked generative cycles, checker-accepted constructions; live replay of the 2026-12-06 transcript battery | Transcript cases pass live; raw-creation stress (2M6-style battery) ≥ prior baselines with 0 false accepts |
| **2MC5** | Small creation policies over a shared exact expression language, MDL library tokens, four exact checkers, and the checker-in-the-loop repair contract (see `2MC5/README.md`); N0–N5 landed 2026-12-23: state-MLP and 0.54M program transformer (wild 1.000 new grammars), G1→G3 library transfer (−37.5% held-out DL), two-seed diversity, round-trip harness (0 false accepts) | Wild exact acceptance >= 0.90 pure neural, zero false accepts, library transfer on a second grammar, 3-seed variance; only on 2MC4 evidence |
| **2MC6** | Python mirror of the seven exact-structure primitives (`lancius_exact.h`) on the model track (see `2MC6/README.md`); expanded training pass landed 2026-12-26: 4 new exact-predicate task families (2256 tasks, strict splits, huge-wild), 5 seeds pass thresholds, generator-first library and G3/G4 parameter policies (wild 100% accepted by construction), 4-layer exact projection stack (raw valid ≤ 14/160 train, pre-badness train 1.544–1.863 / test 1.930–1.992 → exact 0, idempotent 400/400 + matrix 256/256 + huge 64/64), support selector, quad/orbit exact gates vs float MLP baselines (wild 0.413 / 0.422 seed 1; 5-seed wild 0.194–0.413 / 0.375–0.578), all-4 leave-one-case-out recall 0.0, orbit certificates 448/448 + section 448/448, state-only residual move policies on the expanded registry (90 G3 / 120 G4 wild rollouts; G3 0.99–1.01 steps vs random 1.00–1.06, tie on a shallow game; G4 1.00–1.05 vs random 1.73–1.77), canonical normal-form rank/unrank vs naive sampling (300 grid pairs, 500/500 vs 434–449/500 distinct), 162-check gate (172 with the 5 ignored seed artifacts) | Exact predicate gates 1.0 all splits with certificates; projection exact and idempotent; no held-out root case invented (recall 0.0 on all 4); honest baselines and caveats declared |

Construction grammar (`poly_vector_create` checker/parser, rational creation
corpus and exact-acceptance evaluation) lives in **2MC2** under
`2MC2/creation/`; the former 2MC3 half-integer pilot is archived there under
`pilot_2mc3/`. **2MC3 has been re-scoped** (2026-12-20) as wild, on-the-fly
creation: novel checker-accepted witnesses for unseen prompts, with
diversity and search-cost metrics (see `2MC3/README.md`).

## Layout (as phases land)

```
generation_2/2MC/
├── README.md          # this plan
├── 2MC1/README.md     # phase 1: ablation + format + corpus v1
├── 2MC2/…             # specialist creation models + creation/ rational poly_vector task
├── 2MC3/README.md     # wild, on-the-fly creation contract (scoped)
├── 2MC4/…             # FDE integration solver + live battery
├── 2MC5/README.md     # exact language, 4 checkers, N0–N5 policies/library/round-trip
├── 2MC6/README.md     # exact-structure primitives on the model track (4 families, 7 experiments)
└── (models/, corpus*/, training*/ gitignored, as in 2M5)
```

## Relations & standing rules

- Judge ensemble frozen from 2M5 (2M6/2M8 clones); 2MC never retrains
  judges. New checker rows must be *measured* against the frozen
  judge live before any acceptance claim (as `poly_vector_zero` was).
- Work on `main`; commit subjects `DD/MM/YY, HHMMSS: message`.
- Python only where hard-required (Ollama, torch/ONNX tools,
  reference oracles, corpus generation glue) — see
  `docs/PYTHON_PHASEOUT.md`.
- Success for the track: creation-type turns (constructions,
  prescribed-property objects) reach judged-verdict parity with
  solve-type turns — accepted when valid, rejected when wrong,
  with 0 false accepts — driven by models that create, not merely
  recreate priors.
