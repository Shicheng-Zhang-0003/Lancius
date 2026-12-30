# 2MC2 creation — rational `poly_vector_create`

Status (2026-12-17): **rational content-creation task landed under 2MC2**.
The former `2MC3` half-integer pilot and its artifacts were folded into
`creation/pilot_2mc3/` (gitignored local archive); the `2MC3/` phase was
removed from the track. This is the content-creation line of 2MC2, separate
from the per-family predicate baselines in `../README.md`. Creation models
propose content; exact checkers remain the only acceptance oracle.

## Task contract

Prompt parameters: exact rational `t0 = p/q` (reduced with `q > 0`) and
`distinct` (whether the two created polynomials must differ). The model
emits a candidate vector `<p0(t), p1(t)>`; the real contract
(`feature_extractor._parse_candidate_vector` + `verifier5.check` with
`_steps_polyvec_create`) accepts **any** witness with:

- both components evaluating to exact `0` at `t0`;
- `p0 != p1` as polynomials when `distinct = 1` (no requirement when 0).

Unsupported / irrational prompts (`sqrt(2)`, `pi`, `1/0`, ...) fail
closed: no rational parameters are fabricated. Rational prompts are parsed
exactly to `(p, q)`; `_frac` also handles terminating decimals and spaces
around the slash (`2.5 -> 5/2`, `5 / 2 -> 5/2`).

### Canonical witnesses

For `t0 = p/q`, all coefficients are integers on the fixed 1-unit snap
grid:

```
factor view:  p0 = (q*t - p) * (m0*t + n0)
              p1 = (q*t - p) * (m1*t + n1)
canonical:    multipliers = (0, 1, distinct, 1)
expanded:     p0(t) = q*t - p
              p1(t) = q*t - p                  (distinct = 0)
              p1(t) = q*t^2 + (q-p)*t - p       (distinct = 1)
```

The checker accepts any valid witness, so canonical match is diagnostic
only.

## Two model/decoder paths (reported separately)

| head | model output | decoder | role |
|---|---|---|---|
| **raw** | six continuous coefficients `[a0,b0,c0,a1,b1,c1]` | snap to fixed 1/snap_den grid, render expanded text; never reads `p,q`, prompt or checker | **pure-model benchmark** |
| **factor** | four continuous multipliers `[m0,n0,m1,n1]` | snap to fixed grid, expand exactly with the prompt's `(p, q)`: `(q*t-p)*(m*t+n)`, render text | **decoder-enabled exactness** (scale-aware factor output) |

Neither decoder reads checker feedback. The factor decoder does use the
prompt parameters `(p, q)` for exact expansion, as allowed; therefore its
acceptance is not a pure-model result. The factor target multipliers are
constant except for `distinct`; the learned component is mainly the
distinctness choice, while the symbolic expansion supplies the rational
root and scale. Pure-model creation is measured by the raw head.

## Splits (denominator / magnitude held out, never row-random)

All `p/q` are reduced, `q > 0`. Prompt grammar: `"create a new vector of
two nonzero polynomials which zeroes at t = p/q"`, extended with `"distinct
nonzero polynomials ...; the components must not be scalar multiples of
each other"` when `distinct = 1`. The exact contract: both components are
nonzero polynomials, both vanish at `t0`, and for `distinct = 1` the two
components are not scalar multiples of each other (projective
distinctness, not tuple inequality).

| split | rule | rows |
|---|---|---:|
| train | `q in 1..6`, `|p| <= 24` | 370 |
| val | `q in {7,8}`, `|p| <= 24` | 132 |
| test_interp | `q in 9..12`, `|p| <= 24` (unseen denominators) | 224 |
| test_extrap | `q in 1..6`, `25 <= |p| <= 60` (magnitude extrapolation) | 544 |
| test_huge | `q in {13,17,101,1000}`, `|p| ~ 1e3..1e6` | 64 |
| test_zero | `p = 0`, `q in {1,13,1000}` | 2 |
| **test_all** | sum of the four test groups | 834 |

Every row is audited at generation time: the prompt parses back to the
exact `(t0, distinct)` and both the expanded canonical witness and the
factor-expanded witness are accepted by the real exact checker.

Input features (`FEAT=4`): signed log `t0`, signed log `p`,
`log1p(q)`, `distinct`. Targets: raw six coefficients or factor four
multipliers. Generated artifacts are gitignored under
`creation/corpus_polyvec_rational_{raw,factor}/` and
`creation/training_polyvec_rational_{raw,factor}/`.

## Parser fixes and parity

Fixed in both `generation_2/2M/2M1/feature_extractor.py` and
`feature_full.c` (rebuilt `feature_full.so`):

- exact decimals (`t = 2.5` no longer truncates to `2`);
- uppercase variables (`T = 5/2`), `u`/`U` variable, and spaced signs
  (`t = - 5/2`, `t = 5 / 2`);
- distinctness synonyms including `unequal`, `separate`, `not equal`,
  `non-identical`, `differ`, `not be identical`, `not be the same`,
  `scalar multiple`, `proportional`;
- word-boundary variable match in C so letters inside prose do not count;
- the same contract steps and projective distinctness logic in both the
  Python extractor (`_steps_polyvec_create`, Step 7b rep) and the C
  extractor (`feature_full.c` `A_POLYCREATE`: eval0, eval1, nonzero0,
  nonzero1, distinct = not scalar multiples).

`check_parser_parity.py`: **33/33 passed, maxdiff 0.0** across Python and
C feature-extraction paths (21 valid/decimal/synonym/corrected-contract
prompts + 9 zero-component / zero-zero / scalar-multiple candidates + 3
fail-closed irrational/invalid prompts).

## Training commands

```sh
# factor head: 4 -> 256 -> 128 -> 4, 34,692 params (0.035M)
build/bin/train_create \
  generation_2/2MC/2MC2/creation/corpus_polyvec_rational_factor \
  256 128 2000 8 --seed 20261217 --lr 0.003 --lr-min 1.0 --wd 0 --tol 0.5 \
  --save-dir generation_2/2MC/2MC2/creation/training_polyvec_rational_factor \
  --export-lancius generation_2/2MC/2MC2/creation/models/create_polyvec_factor.lancius \
  --lancius-rows 128 --verify-lancius

# raw head: 4 -> 512 -> 256 -> 6, 135,430 params (0.135M)
build/bin/train_create \
  generation_2/2MC/2MC2/creation/corpus_polyvec_rational_raw \
  512 256 2500 8 --seed 20261217 --lr 0.002 --lr-min 1.0 --wd 0 --tol 0.5 \
  --save-dir generation_2/2MC/2MC2/creation/training_polyvec_rational_raw \
  --export-lancius generation_2/2MC/2MC2/creation/models/create_polyvec_raw.lancius \
  --lancius-rows 128 --verify-lancius
```

Export verify maxrel: factor **5.223e-16** (128 rows), raw
**1.094e-14** (128 rows).

## Exact-checker evaluation

`python3 generation_2/2MC/2MC2/creation/scripts/eval_polyvec_rational.py`

### Factor head (decoder-enabled; multiplier target `(0,1,distinct,1)`)

| split | n | accepted | parse | canonical | d0 acc | d1 acc | raw MAE | raw max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 370 | 370/370 | 370/370 | 370/370 | 185/185 | 185/185 | 0.0006 | 0.0031 |
| val | 132 | 132/132 | 132/132 | 132/132 | 66/66 | 66/66 | 0.0022 | 0.0071 |
| test_interp | 224 | 224/224 | 224/224 | 224/224 | 112/112 | 112/112 | 0.0051 | 0.0175 |
| test_extrap | 544 | 544/544 | 544/544 | 544/544 | 272/272 | 272/272 | 0.0012 | 0.0058 |
| test_huge | 64 | 64/64 | 64/64 | 64/64 | 32/32 | 32/32 | 0.0769 | 0.3450 |
| test_zero | 2 | 2/2 | 2/2 | 2/2 | 1/1 | 1/1 | 0.0006 | 0.0012 |
| **test_all** | **834** | **834/834** | 834/834 | **834/834** | 417/417 | 417/417 | 0.0081 | 0.3450 |

Controls: train-mean prior accepted 834/834 (decoder injects the prompt
root) but canonical only **417/834**; distinct-blinded input on `d=1`
accepted **0/417** (canonical 0/417), showing the model does use the
distinctness bit.

### Raw head (pure model, no prompt injection)

| split | n | accepted | parse | canonical | d0 acc | d1 acc | raw MAE | raw max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 370 | 342/370 | 370/370 | 342/370 | 160/185 | 182/185 | 0.0959 | 0.777 |
| val | 132 | 84/132 | 132/132 | 84/132 | 35/66 | 49/66 | 0.2240 | 1.858 |
| test_interp | 224 | **0/224** | 224/224 | 0/224 | 0/112 | 0/112 | 0.9702 | 4.337 |
| test_extrap | 544 | 3/544 | 544/544 | 3/544 | 1/272 | 2/272 | 3.3771 | 25.562 |
| test_huge | 64 | 0/64 | 64/64 | 0/64 | 0/32 | 0/32 | 126038 | 1000963 |
| test_zero | 2 | 1/2 | 2/2 | 1/2 | 1/1 | 0/1 | 0.1122 | 0.516 |
| **test_all** | **834** | **4/834** | 834/834 | **4/834** | 2/417 | 2/417 | 9674 | 1000963 |

Controls (test_all): train-mean prior 2/834 (canonical 0/834);
distinct-blinded on `d=1` 0/417. The raw continuous head snaps to an
integer grid only and fails unseen denominators, magnitude extrapolation
and huge rationals (tanh MLP saturation, no prompt-root decomposition).

## Live-instruction stress battery

`python3 generation_2/2MC/2MC2/creation/scripts/stress_polyvec_rational.py --mode factor|raw`
runs 35 natural-language instructions through user parsing -> model ->
decoded text -> exact checker (`pipeline`), plus a direct intended-params
model run (`model_ok`).

| category | n | factor pipeline | factor model_ok | raw pipeline | raw model_ok |
|---|---:|---:|---:|---:|---:|
| unseen_denom | 9 | 9/9 | 9/9 | 5/9 | 5/9 |
| extrap_magnitude | 4 | 4/4 | 4/4 | 1/4 | 1/4 |
| huge_rational | 3 | 3/3 | 3/3 | 0/3 | 0/3 |
| decimal_prompt | 4 | 4/4 | 4/4 | 4/4 | 4/4 |
| parser_edge | 8 | 8/8 | 8/8 | 7/8 | 7/8 |
| contract_phrasing | 4 | 4/4 | 4/4 | 3/4 | 3/4 |
| irrational_reject | 3 | 3/3 | n/a | 3/3 | n/a |
| **total** | **35** | **35/35** | **32/32** | 23/35 | 20/32 |

All parser-edge phrasings now parse exactly; irrational/invalid prompts
fail closed. The factor pipeline reaches 35/35 checker acceptance, but see
the interpretation caveat below.

## Interpretation and limits

- **Pure-model result (raw head):** fails off the learned grid; 4/834
  test accepted. It confirms the scale/denominator cliff that motivated
  the factor recommendation.
- **Decoder-enabled result (factor head):** 834/834 exact-checker
  acceptance, including unseen denominators, magnitude extrapolation and
  huge rationals, with a 0.035M model. This is real exact-checker
  acceptance with prompt parameters used by the decoder and no checker
  feedback, but **it is not evidence that the neural model creates
  arbitrary content by itself**: the decoder injects the exact root
  `(q*t-p)` and the canonical multiplier target is constant except for
  the distinct bit. The prior control also accepts 834/834 through the
  decoder; the model's measurable contribution is the distinctness flag.
- Irrational prompts have an explicit fail-closed contract; no model is
  claimed to construct irrational witnesses.
- No model is promoted from this task; it is an advisory creation
  substrate for later integration. Tokens/autoregressive creation was not
  needed for this task because exact factor multipliers on the fixed grid
  are representable; a token head remains future work for non-factor
  grammars.

## Files

- `scripts/polyvec_common.py` — features, canonical/factor witnesses,
  formatter, fixed-grid snap, exact-checker wrapper.
- `scripts/gen_corpus_polyvec_rational.py` — audited rational split
  generator (`raw` and `factor` corpora).
- `scripts/eval_polyvec_rational.py` — exact-acceptance evaluator with
  controls.
- `scripts/stress_polyvec_rational.py` — natural-language stress battery
  (pipeline vs model-only, parser edges, irrational fail-closed).
- `scripts/check_parser_parity.py` — Python/C parser parity check.
- `pilot_2mc3/` — gitignored archive of the absorbed 2MC3 half-integer
  pilot (scripts, README, local artifacts).
- `corpus_polyvec_rational_*`, `training_polyvec_rational_*`, `models/`
  — gitignored local data/checkpoints/exports from the runs above.
