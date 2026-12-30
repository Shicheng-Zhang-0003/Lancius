# 2MC6 — exact-structure primitives with learned components

Status: **expanded training pass landed (2026-12-26)**. The seven
exact-structure primitives that landed in the central C framework
(`include/lancius/lancius_exact.h`, `src/train/lancius_exact.c`,
`examples/train_exact6.c`) are mirrored in Python and trained/evaluated as
models over four procedural task families plus the 2MC5 G3/G4 grammars.
**2256 tasks** (2x the first pass), strict splits, huge-value wild, **5 seeds**
(all pass every threshold), a 4-layer projection stack, leave-one-case-out
checks for all four root cases, per-class confusion matrices, an expanded
residual-game registry (16 G3 / 12 G4 train specs; 10 G3 / 12 G4 wild specs)
and larger checks on every experiment. `exact6.py` holds the contracts, tasks
and residual-game task registry, `train6.py` the models and results
(`--seed`, `--seeds N`, `--out-json`),
`tools/audit/test_2mc6_contract.py` the gate (174 checks on a clean tree, 172
when all five ignored seed-result files are present). Seed-1 results are in
`corpus_6/results.json`; seeds 2–5 are `results_seed2..5.json` (all
gitignored; regenerate with `train6.py --seeds 5`). Everything is uncommitted
working-tree work under the 2MC series rules: exact code decides acceptance,
tool-assisted results are declared.

## The bet

The C trainer `train_exact6` showed the primitives work numerically. This
phase asks the 2MC model-track question: with a small learned component in
front of (or inside) each exact primitive, where does the exact part carry the
result and where does the network still fail? Float MLPs are kept as honest
baselines. No new capability is claimed: generator acceptance below is by
construction.

## New task families (`exact6.py`)

| family | witness / label | train / val / interp / wild | labels | wild |
|---|---|---:|---|---|
| `quad_root_case` | classify `a*x^2+b*x+c` (`a != 0`) by exact discriminant case | 480 / 160 / 240 / 160 | 4 balanced | huge coefficients (`>10^9`) |
| `hermite_support` | pick a valid 2-point Hermite support for `H(t0)=u, H(t1)=v` | 192 / 64 / 64 / 128 | 3 support masks, all splits mixed | huge points (`>10^8`) |
| `matrix_orbit` | classify the GL(2,Q)-orbit type of a 2x2 rational matrix | 192 / 64 / 64 / 128 | 4 balanced | huge entries (`>10^8`) |
| `gen_form` | pick a valid matrix-spectrum generator form for `(T, D)` | 128 / 48 / 48 / 96 | 2 balanced (`D == 0`, `D != 0`) | huge invariants (`>10^6`) |

Plus the 821 2MC5 tasks (G3/G4) unchanged, which feed the generator-policy and
residual-game experiments. No full task spec crosses splits or repeats (scalar
value pools such as `t0`, `T` or `u` can appear in more than one split under
different full specs), and every label is checked against the exact oracle in
the gate. Residual-game task specs also live in `exact6.py`
(`G3_RESIDUAL_TRAIN/WILD`, `G4_RESIDUAL_TRAIN/WILD`, `residual_specs()`);
their train and wild full specs are disjoint. Coefficient order follows
`lancius_exact.h`: projective/admin tuples are descending `(A, B, C)`,
Hermite/G3 game arrays ascending `(c0, c1, c2)`; `exact6.py` states this and
the gate pins both conventions. The `gen_form` train pool uses wider rational
pools (T range `[-15, 15]`, denominator 1–5) so the 64 `D == 0` and 64
`D != 0` train tasks are distinct; nonzero `D` draws exclude zero in every
split.

## Experiments and measured results (seed 1)

| # | experiment | exact part | learned part | measured |
|---|---|---|---|---|
| 1 | generator-first | exact generators + symbolic verify, `quad_section`/`quad_same_orbit`; G3/G4 generator sampler | `gen_form` tree, G3/G4 parameter MLP | quad lib 144/144, matrix lib 240/240 (3/3 kinds on 6 root cases, 5/5 forms), D == 0 affine/conj 48/48; `gen_form` tree depth 1 valid 1.0 all splits, float MLP (162 params, 2→32→2, 1200 steps) 1.0/1.0/1.0/0.5 wild (wild 0.50, 0.50, 0.7708, 0.50, 0.50 on seeds 1–5); MLP validity by regime over all four splits: `D == 0` 112/160 on 4 of 5 seeds (138/160 seed 3) and `D != 0` 160/160 on all 5; wild alone: `D == 0` 0/48 (26/48 seed 3), `D != 0` 48/48; sampler 2560/2560 accepted (1280 `D == 0` + 1280 `D != 0`), mean unique 4.353 (`D == 0` mean 7.769 of 8, min 6; `D != 0` exactly 1 companion witness), tasks with >= 2 witnesses 0.50; G3 policy 640/640 wild accepted, mean unique 16.0/16, ge2 1.0; G4 320/320 accepted, mean unique 15.65; G3 target MSE wild 1.24e5 (interp 3.9–4.7), G4 wild 0.05–0.11 (interp 1e-4–8e-4) |
| 2 | projection stack | exact `quad_project` / matrix repair after each layer, residual check | 4-layer proposal MLP (train 160, test 128, 800 steps) | pre-badness over 5 seeds: train 1.544–1.863, test 1.930–1.992 (seed 1: 1.544/1.738/1.688/1.650 train, 1.930/1.961/1.961/1.961 test); raw valid train 0–14 of 160 (seed 1: 13/3/7/7), test 0–2 of 128; projected 160/160 + 128/128 at every layer; MSE 13.15→0.00209, 10.49→0.00156, 10.62→0.00120, 11.17→0.00095; residual 0 and `P(P(x))=P(x)` 400/400; matrix 256/256 valid + idempotent; huge-invariant matrix (T = 10000019/7, D = -1000000007/13) 64/64 |
| 3 | support selector | exact 2-point Hermite support solve | depth-1 predicate tree; float MLP baseline | tree valid 1.0 all splits, gate valid by mask 112/112 (T2T-only), 112/112 (T2_1-only), 224/224 (both); MLP 226 params 1.0/0.9219/0.8906/0.7969 wild (wild 0.719–0.797 over 5 seeds); MLP by mask seed 1: T2T-only 98/112, T2_1-only 88/112, both 224/224 |
| 4 | quad exact gate | exact-predicate tree (integer Gini) + exact certificate on all 1040 tasks | float MLP baseline (516 params); leave-one-case-out trees | tree depth 3, accuracy 1.0 all splits, certificates 1040/1040; MLP 0.9563/0.5125/0.4042/0.4125 (train/val/interp/wild; wild 0.194–0.413 over 5 seeds); wild per-class recall seed 1 {rational 0.975, double 0.675, irrational 0.0, none 0.0}, confusion wild `[[39,1,0,0],[13,27,0,0],[10,29,0,1],[0,40,0,0]]` (rows true, cols predicted); all four leave-one-case-out trees (360 train, 40 wild each) have wild recall 0.0 |
| 5 | orbit space | exact type tree, canonical form, section, conjugator `P`, `P C P^-1 = M`, Cayley-Hamilton certificate | float MLP baseline (708 params); section sampler | tree depth 3, acc 1.0 all splits; MLP 1.0/0.6406/0.75/0.4219 (wild 0.375–0.578 over 5 seeds); wild per-class recall seed 1 {scalar 0.031, distinct-rat 0.719, repeated 0.625, irrational 0.312}; certificates 448/448; section 448/448 valid, mean unique non-scalar 7.973 of 8 group elements (all 336 non-scalar tasks have a distinct witness; the raw 0.75 rate is 336/448 because the 112 scalar tasks have no distinct witness) |
| 6 | residual games | exact penalty, 4 G3 / 3 G4 moves, dense reward, greedy expert | move-policy MLP on state-only features (G3 612, G4 483 params; hidden 32, 1500 steps; no expert rewards shown) vs uniform random legal moves | expert states 244 G3 + 192 G4 from 16 + 12 train specs (wild specs disjoint; 10 G3 / 12 G4 wild specs -> 90 G3 and 120 G4 rollouts); train action accuracy 1.0/1.0; loss 1.4424→0.0009 (G3), 1.2119→0.0002 (G4); G3 90/90 solved, mean steps 0.99–1.01 vs random 1.00–1.06 (shallow game: no policy gain claimed); G4 120/120 solved, mean steps 1.00–1.05 vs random 1.73–1.77 on all 5 seeds; 0 false accepts/rejects vs 2MC5 checker; 0 reward-telescoping mismatches |
| 7 | unique normal form | exact encode/decode, Cantor rank/unrank, canonical normalization | naive coefficient sampler baseline | grid 24 values -> 300 pairs, 300/300, duplicate ranks 0, encode round-trip 9/9; canonical rank decode round-trip 500/500 (by construction); naive raw coefficient triples 434/500 distinct canonical forms seed 1 (seeds 2–5: 443, 445, 449, 443; 10.2–13.2% duplicate mass) |

Five seeds repeat the picture (all thresholds pass; ~2.5–4.2 s per seed;
deterministic per seed except the `wall_s` timing field): quad MLP wild
0.413 / 0.244 / 0.350 / 0.394 / 0.194, orbit MLP wild 0.422 / 0.469 / 0.375 /
0.438 / 0.578, support MLP wild 0.797 / 0.773 / 0.719 / 0.789 / 0.766,
`gen_form` MLP wild 0.50 / 0.50 / 0.7708 / 0.50 / 0.50, residual policy G4
steps 1.00 / 1.00 / 1.00 / 1.05 / 1.05 vs random 1.73 / 1.77 / 1.73 / 1.76 /
1.73, G3 policy 0.99 / 0.99 / 1.01 / 1.00 / 0.99 vs random 1.00 / 1.02 / 1.06 /
1.03 / 1.02, naive coefficient duplicates 66 / 57 / 55 / 51 / 57 of 500.

## What the numbers do not show

- **Generator-first is validity by construction.** The library hard-codes the
  declared solution form; the G3/G4 policy only picks free parameters of a
  fixed 16-witness seed set and the exact quantizer/check keeps every sample
  valid. G3 wild target MSE is 1.2e5: the MLP does not extrapolate magnitude
  at all; validity comes from the exact generator, not from the model. This is
  a different claim from 2MC5 N3 (learned tokens, wild 1.000).
- **Held-out cases recall 0.0 for all four classes.** An exact predicate tree
  can only choose classes it has seen; it cannot invent any of the four root
  cases when that class is removed from training.
- **`gen_form` float baseline splits by regime.** Across all four splits
  the MLP is exact on `D != 0` (160/160, all seeds) and on the
  in-distribution `D == 0` tasks, but wrong on the wild `D == 0` affine half:
  0/48 for seeds 1, 2, 4, 5 and 26/48 for seed 3 (all-split `D == 0`:
  112/160, 138/160 seed 3). The two-class encoding makes it predict the
  companion form for zero-determinant inputs where only affine/conjugate
  forms are valid. In-distribution (train/val/interp) it scores 1.0.
- **`gen_form` sampler diversity is structural.** The `D == 0`
  affine/conjugate tasks reach a mean 7.769 unique witnesses of 8 (min 6);
  the `D != 0` half has the single companion witness (mean unique exactly 1,
  all seeds). The overall mean unique 4.353 and the 0.50 share of tasks with
  >= 2 witnesses follow from that split, not from search.
- **Residual games are shallow and use state-only features.** The policy sees
  only state features (coefficients, exact residual indicators, zero/prop
  flags, badness); no expert reward or move value is given. Uniform random
  legal moves also solve 90/90 G3 and 120/120 G4 wild rollouts, and on the G3
  game random moves average ~1 step, the same as the policy, so no G3 policy
  advantage is claimed. On G4 the policy takes fewer steps on all five seeds
  (1.00–1.05 vs 1.73–1.77). Random G4 mean reward is close to the policy
  (2.57–2.64 vs 2.57–2.67) because extra steps collect extra penalty drop;
  mean reward is not comparable across step counts.
- **Float baselines are small raw-feature MLPs**, not tuned straw rivals (quad
  3→64→4, orbit 6→64→4, support 4→32→2, gen_form 2→32→2). Their wild drop is
  the expected magnitude-extrapolation failure (except the `gen_form` regime
  split above); the exact gates are exact on all splits because they test
  exact predicates.
- **The canonical-rank 500/500 is a round-trip check by construction** (500
  distinct canonical pairs drawn without replacement decode to 500 distinct
  normal forms). The informative evidence is the 300-pair rank image with 0
  duplicate ranks and the naive raw-coefficient contrast (434–449/500 distinct
  canonical forms).
- **Seed coverage is 5 runs** of a ~3 s trainer; the gate pins seed 1 and
  checks seeds 2–5 against fresh runs only when those ignored files exist.
- **C vs Python.** The C module is bounded by int64 storage with fail-loud
  overflow (covered by `audit_exact_train`, 193 checks). The Python mirror
  uses unbounded `Fraction`, so the gate does not exercise overflow; it pins
  the exact contract semantics, splits, baselines and model results.

## The gate

`tools/audit/test_2mc6_contract.py` (174 checks on a clean tree, 8 sections;
+2 when `corpus_6/results.json` exists, +2 per optional seed-2..5 artifact):
quadratic predicates/cases/certificates, Hermite support masks/solves,
generators and symbolic verification, projection fixed points/residual
rejection/idempotence/matrix repair and huge-invariant matrix projection, orbit
invariants/canonical/section/orbit equality/conjugator, game penalties/moves/
reward telescoping/expert, normal-form codes/rank-unrank/canonical vs naive
sampling, and the task registry, split disjointness, label oracles, wild
magnitudes, residual-game registry disjointness, by-mask and by-regime
coverage, confusion matrices, all-four held-out root cases, `train6` seed-1
thresholds and saved-artifact comparison. It runs in both `make check-2mc` and
`make check` and passes on a clean tree without `corpus_6/` (artifact
comparison is skipped when the ignored files are absent).

## Files

```
generation_2/2MC/2MC6/
├── README.md            # this file
├── scripts/exact6.py    # Python mirror of lancius_exact.h + 4 task families (2256 tasks)
├── scripts/train6.py    # numpy MLPs, 7 experiment sections, thresholds, results JSON
└── corpus_6/            # gitignored results.json (+ results_seed2..5.json when run)
```

## Open

- Learned method invention (not handed a solution form) is still open; the
  held-out-case experiments are the explicit negative.
- A generator that searches an open witness space instead of a fixed 16-seed
  set would make diversity a real metric.
- Live replay / 2M8 bridge still needs Ollama, same as 2MC4 P3 and 2MC5.
