# 2MC3 - wild, on-the-fly creation

Status: **M0–M10 measured (2026-12-23, corrected checker contract)**. `2MC2`
recreates calibrated predicate rows and scores fixed-corpus witnesses;
2MC3 is the phase where the model has to *construct* a valid object for a
prompt it has never seen, with the exact checker as the only acceptance
oracle.

**Checker contract correction (2026-12-23).** The `poly_vector_create`
checker and every prompt now require both components to be **nonzero**
polynomials and, when `distinct = 1`, **not scalar multiples** of each other
(projective distinctness, not tuple inequality). Zero vectors and
proportional components were previously accepted on many prompts and
inflated the floors: every number in this file was recomputed under the
corrected contract. Prompts now say "nonzero polynomials" and, for
distinct, "not scalar multiples of each other".

## Why 2MC3 is not 2MC2

2MC2 measures how well a model recreates the three masked predicate
coordinates (53/57/61) of an existing row, or how well a decoder expands a
factor form on a fixed grid. Both are *recognition* tasks: the answer is
already implicit in the row or the prompt root. 2MC3 asks for a witness:

```
prompt  ->  parse to a typed task spec  ->  propose candidates
        ->  exact checker accept/reject  ->  rank/repair  ->  emit witness
```

The model never decides acceptance. It proposes, ranks and repairs; the
checker accepts. Success is measured by exact-checker acceptance of
*novel* witnesses, not by oracle agreement with a stored label.

## Definitions

- **Wild prompt**: natural-language or structured instruction whose
  phrasing template, denominator/magnitude range, or grammar combination
  was not in training. Irrational/unsupported prompts must fail closed.
- **True creation**: the pipeline emits at least one witness the exact
  checker accepts, and the witness was produced by search/generation, not
  by copying a canonical row. Report distinct valid witnesses per prompt,
  not just the first hit.
- **Tool-assisted vs pure-model**: any symbolic step (exact expansion,
  grammar enumeration, residual solving) must be declared. A result that
  uses the prompt root or a symbolic solver is reported separately from a
  raw neural proposal, exactly as 2MC2 reports factor vs raw heads.
- **False accept**: a witness emitted as valid that the checker rejects.
  This must be structurally impossible (checker gates emission); any
  occurrence is a bug, not a metric.

## Scope of v0

- Grammar: the existing rational `poly_vector_create` checker
  (`2MC2/creation/`) as the first task, since its checker, parser and
  corpus already exist and are audited.
- Second grammar after v0: one more exact construction checker from
  `tools/prm/algos.py` (e.g. prescribed-root or system-solve), chosen only
  when its checker is already exact and its witness space is non-trivial.
- The generator may be: grammar enumeration + learned proposal over
  integer grids, beam search with a learned value head, or iterative
  repair from checker residuals. The proposal/value/repair heads are the
  trainable part; the checker is not.
- No autoregressive token head in v0 unless the proposal ablation shows
  the structured search is the bottleneck.

## Splits and leakage

Group-wise by instance parameters and phrasing template, never row-random:

The task builder splits by template family x parameter group (`wild_common.py`
`SPLITS` / `PARAM_GROUPS`):

| split | templates | parameter groups |
|---|---|---|
| train | canonical, component_note | seen |
| val | angle (unseen template) | seen |
| test_interp | unequal, separate (unseen templates) | seen, interp |
| test_wild | not_same, spaced_sign, decimal (unseen templates) | interp, extrap, huge, zero |
| test_adversarial | canonical, angle | huge, zero (near-miss / unsupported forms) |

No prompt text (template x parameter instance) appears in two splits, but
parameter groups are shared across some splits by design: `seen` covers
train, val and the seen-parameter part of test_interp; `interp` appears in
test_interp and test_wild; `huge`/`zero` appear in test_wild and
test_adversarial. The test_wild templates are unseen in train and val; the
adversarial near-miss prompts reuse two earlier templates on held-out
parameter groups. The wild split is the headline; interpolation is reported
only for comparison. 2MC5's new grammars use stricter splits (each parameter
group belongs to one split only; see `2MC5/README.md`).

## Metrics (per split)

| metric | meaning |
|---|---|
| exact acceptance | prompts with >=1 checker-accepted witness / prompts |
| unique witnesses | distinct accepted witnesses per prompt (mean, median, max) |
| coverage | fraction of the checker's witness space reached (bucketed by form) |
| search cost | proposals evaluated, checker calls, wall time to first accept |
| value calibration | predicted accept probability vs measured, ECE |
| fail-closed | unsupported prompts rejected with no fabricated witness |
| false accept | must be 0 |
| diversity | pairwise distance / form histogram of accepted witnesses |
| pure vs tool-assisted | reported separately, never merged |

## Gates (fixed before training)

- Wild exact acceptance >= 0.90 with >= 2 distinct accepted witnesses on
  >= 50% of solvable wild prompts.
- Interpolation acceptance >= 0.98; adversarial false-valid = 0.
- No split where acceptance comes from a single canonical form only.
- Value head ECE <= 0.05 before the search budget is tuned.
- Search budget capped (checker calls per prompt); report cost at the cap.
- All checkers exact; no model-generated label ever enters acceptance.

## Milestones

- **M0** contract + corpus/task spec for `poly_vector_create` wild prompts
  (done: `scripts/wild_common.py`; 545 tasks, all prompts re-parsed and
  audited to the exact `(t0, distinct)` spec, 0 failures; unsupported
  prompts fail closed 3/3).
- **M1** generator v0 (grammar enumeration + exact checker), measure
  coverage/search cost; this is the floor any learned proposal must beat
  (done: `scripts/eval_wild_generator.py`; re-measured 2026-12-23).
- **M2** learned proposal/value head; ablation vs M1 at equal checker budget
  (value head v0 measured: mixed, see below; re-measured 2026-12-23).
- **M3** checker world model + repair, wild/adversarial stress
  (measured: MLP world model fails, exact repair succeeds, OLS misses 6
  huge-`t0` wild prompts on rational snap, see below; re-measured 2026-12-23).
- **M4** second grammar (`poly_vector_zero` common-root task; measured:
  exact solver 1.000, bounded pure grid 1.000 seen / 0.250 interp / 0.000
  wild, see below).
- **M5** program representation + MDL library learning (measured: 4
  abstractions, held-out description length -51.4%, see below).
- **M6** program-token policy with the exact checker in the loop
  (measured: 0.84 val / 0.70 wild for base tokens, 1.00/0.863 with the
  learned library, see below; re-run 2026-12-23).
- **M7** scale-equivariant (log-polar) representation (measured: regression
  error drops ~5 orders, exact repair still 0.000, see below).
- **M8** activation and Newton-loss study (measured: tanh dominates the
  policy, no activation repairs the world model, see below).
- **M9** e-graph memory prototype (measured: 10x compression at K=7).
- **M10** semantic loss / t-norm decoder (measured: no gain over BCE).

## M1 results (2026-12-23, exact checker, root 64 / grid 2048 proposal budgets)

`corpus_wild/m1_floor.json`; `root` = tool-assisted factor proposal
`(q*t-p)*(m*t+n)` (uses prompt parameters; proportional multiplier pairs
are skipped for `distinct = 1`), `grid` = pure expanded integer-coefficient
proposal from `[-2,2]^9` (never reads the prompt).

| split | n | root solved | root unique | grid solved | grid unique | grid multi-witness |
|---|---:|---:|---:|---:|---:|---:|
| train | 100 | 1.000 | 23.50 | 0.080 | 0.60 | 0.080 |
| val | 50 | 1.000 | 23.50 | 0.080 | 0.60 | 0.080 |
| test_interp | 160 | 1.000 | 23.50 | 0.075 | 0.56 | 0.075 |
| test_wild | 204 | 1.000 | 23.50 | 0.118 | 4.28 | 0.118 |
| test_adversarial | 31 | 0.903 (fail-closed 1.0) | 21.23 | 0.387 | 17.81 | 0.387 |

Read honestly:

- The root proposal solves 100% at the first proposal by construction; it
  is a coverage/diversity probe, not a creation score. It finds many
  non-canonical witnesses (canonical-first rate 0.0), which is what the
  diversity metric is for. Root unique counts distinct projective witness
  pairs (23.50 mean in the 64-call budget).
- The pure grid proposal is the real neural-substrate floor: **0.080 train /
  0.080 val / 0.075 interp / 0.118 wild** at the 2048-call cap, and **0.000 /
  0.000 / 0.000 / 0.088 at 64 calls**. On wild, all 18 prompts solved within
  64 calls and 18 of the 24 solved within 2048 calls are `t0 = 0` prompts
  (any component with `c = 0` vanishes at 0); the other 6 are
  small-denominator interp prompts. No extrapolation or huge-rational
  prompt is solved. An integer coefficient set bounded by 2 can only have
  roots `p/q` with `q | leading coefficient`, so large-`q` prompts are
  unrepresentable: an expressivity limit, not a training failure.
- Adversarial unsupported prompts (`sqrt(2)`, `pi`, `1/0`) fail closed in
  both modes (no fabricated witness), as required. Its grid quantity is
  12/31 = 0.387, all `t0 = 0` prompts.
- The pre-fix table (train 0.600, wild 0.559) counted the zero polynomial
  `p0 = p1 = 0` as an accepted witness on `distinct = 0` prompts. The
  corrected contract rejects zero components, so those figures are
  superseded.

Next (M2): a learned proposal/value head over the same candidate grammar,
compared with the grid floor at equal checker budget; the value head must
rank promising candidates because the grid is too sparse to enumerate.

## M2 value head (2026-12-23, mixed / negative OOD)

`scripts/gen_value_corpus.py` labels pure grid candidates with the exact
checker (FEAT 10 = 4 prompt + 6 coefficients, OUT 1) and
`scripts/eval_value_search.py` ranks a 2048-candidate pool by the value
head, exact-checks the top 64, and compares with complexity order at the
same budget (4,929-param `10->64->64->1` BCE model).

Protocol fix: under the corrected contract the first 256 grid candidates
contain **zero** positive training candidates (the old positives were
zero-vector witnesses), so the v0 corpus was regenerated with the same
2048-candidate pool the evaluator ranks: 240 train / 120 val / 5,004 wild
positives (pos rate 0.117% / 0.117% / 1.198%; only 8 train and 24 wild
prompts contribute any positive). Rows: 204,800 train; the balanced variant
duplicates train positives x8 (1,920 positives, 0.93%). Both trained 30
epochs, batch 256, seed 1; `corpus_wild/value_v0.json`, `value_bal.json`.

| run | split | value solved / unique | baseline solved / unique |
|---|---|---:|---:|
| v0 (2048 cands, 0.12% pos) | train | 0.060 / 0.10 | 0.000 / 0.00 |
| v0 | val | 0.060 / 0.10 | 0.000 / 0.00 |
| v0 | test_interp | 0.050 / 0.07 | 0.000 / 0.00 |
| v0 | test_wild | 0.103 / 0.98 | 0.088 / 0.27 |
| balanced (2048 cands, pos x8) | train | 0.080 / 0.60 | 0.000 / 0.00 |
| balanced | val | 0.080 / 0.60 | 0.000 / 0.00 |
| balanced | test_interp | 0.075 / 0.56 | 0.000 / 0.00 |
| balanced | test_wild | 0.029 / 0.22 | 0.088 / 0.27 |

Read honestly: the baseline (complexity order, 64 calls) solves 0.000 on
train/val/interp because the first 64 grid candidates contain no valid
witness. The v0 head finds the rare positives on wild (0.103 vs 0.088
solved; unique 0.98 vs 0.27) but only because 24 wild prompts have
positives; the balanced head memorizes the 8 train prompts and collapses
OOD (0.029 wild, -0.059 vs baseline). The pre-fix v0 row (wild 0.103 vs
baseline 0.559) was inflated by zero-vector positives. This is a negative
OOD result for M2: with the corrected contract the pure grid is too sparse
to train a value head, and a useful value model needs scale-aware
features or a checker world model rather than a wider MLP.

## M3 checker world model + repair (2026-12-20)

`scripts/gen_world_corpus.py` builds a world-model corpus: 4 prompt
features + 6 coefficients + scale-aware interactions `[a0*t0^2, b0*t0,
a1*t0^2, b1*t0]`, target = exact residuals `(r0, r1)` (FEAT 14, OUT 2).
`scripts/eval_world_repair.py` proposes `(a0,b0,a1,b1)` from nonzero
integer pairs (zero components violate the contract), predicts residuals,
repairs `c = -r_hat`, and lets the exact checker decide. References: exact
symbolic repair and no repair.

| method | split | solved | unique | first |
|---|---|---:|---:|---:|
| MLP world (`14->64->64->2`, 5,250 params) | test_wild | **0.000** | 0.00 | — |
| MLP world + linear skip (`--skip`, 5,280 params) | test_wild | **0.000** | 0.00 | — |
| exact symbolic repair | test_wild | 1.000 | 12.16 | 1.00 |
| OLS world model (closed form) | test_wild | **0.971** | 11.63 | 1.00 |

The MLP world model reaches val residual MSE 1.53 (raw units) and repairs
**nothing**: residual cancellation needs near-exact prediction, and the
normalized tanh MLP does not deliver it on extrapolated magnitudes. Adding
the linear skip path (`train_create --skip`, checkpoint v2 `CR8D`,
backward-compatible with v1) cuts val MSE to 0.233 but test MSE explodes
(1.27e14) on huge-`t0` extrapolation and repair is still 0.000. The
diagnostic least-squares fit on the same features recovers the relation
exactly (weights 1 on `c0, a0*t0^2, b0*t0` and `c1, a1*t0^2, b1*t0`,
everything else ~1e-15). With the corrected proposal set and a 64-call
budget the OLS repair solves 198/204 wild tasks (0.971): on 6 huge-`t0`
prompts its float prediction, snapped with `limit_denominator(10^6)`,
misses the exact rational constant and every check fails. The declared
exact symbolic repair solves 204/204 (tool-assisted ceiling, not a
creation score). So the interaction features are sufficient and the
failure is the MLP's ability to represent an exact linear map at scale
(spectral bias / tanh saturation); even a linear fit needs exact
arithmetic to convert its prediction into an exact witness.

## M4 second grammar: `poly_vector_zero` (2026-12-20)

`scripts/wild_polyzero.py` builds 96 audited tasks for a different task
type: given `<p(t), q(t)>` of two quadratics, create a value `t` where the
whole vector is zero (a rational root common to both). The checker is the
2M1 extractor's own discriminant/root/intersection path, re-parsed and
re-computed for every prompt (0 audit failures, acceptable set exactly
`{t0}`). Four phrasing templates and three parameter groups are split by
template/group.

| split | n | exact solver | pure grid (q<=12, |p|<=24, budget 64) | grid first |
|---|---:|---:|---:|---:|
| train | 32 | 1.000 | 1.000 | 16.75 |
| val | 16 | 1.000 | 1.000 | 16.75 |
| test_interp | 16 | 1.000 | 0.250 | 62.0 |
| test_wild | 32 | 1.000 | **0.000** | — |

Same shape as the first grammar: the exact symbolic solver is 100% by
construction (tool-assisted), while bounded pure enumeration collapses as
soon as `t0` leaves the grid (large denominators/magnitudes). No learned
model is attached to this grammar yet; it exists as a second exact checker
to test transfer once one is.

## M5 program representation + library learning (2026-12-20)

`scripts/program_library.py` represents witnesses as small polynomial
programs (`t`, rational constants, add, mul, pow2) instead of coefficient
vectors. The canonical witness for a task is `p0 = q*t - p`,
`p1 = p0*(1 + d*t)`. A greedy MDL loop anti-unifies pairs of subterms and
keeps an abstraction only when

```
DL = sum_programs size(rewrite(prog, library))
     + lambda * sum_defs size(definition)
```

decreases. Learned on the 200 train programs, applied to 728 held-out
programs:

```
A0 := ($0 * t) + $1                 # linear root form
A1 := A0($0, $1) * (1 + t)          # distinctness construction
A2 := A0($0, -1)                   # constant specialization
A3 := A0($0, 2)
train DL      1200.0 -> 558.0
held-out DL   4368.0 -> 2124.0   (-51.4%)
held-out uses A0 486, A1 182, A2 30, A3 30
```

This is the first result matching "invent a reusable mathematical
concept": the learner discovers the linear root form and the construction
that turns one witness into a distinct second one, and the abstractions pay
for themselves on held-out programs. It is still small: a hand-written
program language, four abstractions, and constant specializations that
transfer only because the same constants recur. Extending the program
language and testing whether learned abstractions help a bounded
enumerator on a *new* grammar is the next step.

`scripts/bounded_enumerator.py` tests whether the library helps search:
enumerate first-component programs as coefficient triples up to a node
budget, with and without `A0(a,b) = a*t + b` (constant arguments cost 3
nodes instead of the 5-node `add(mul(c,t),c)`), and count held-out tasks
whose `p0` vanishes exactly at `t0`.

| budget K | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| without library | 0.050 | 0.050 | 0.099 | 0.099 | 0.099 | 0.099 | 0.099 |
| with library | 0.050 | 0.050 | **0.132** | 0.132 | **0.176** | 0.176 | **0.253** |

The library helps at every budget from 3 on and roughly doubles coverage
at K=7 (0.099 -> 0.253). Both remain low: this is bounded enumeration with
small constants, not full creation, and the no-library curve saturates
because bounded integer coefficients cannot represent large-denominator
roots. The positive signal is that a learned abstraction changes the search
frontier, which is the property 2MC3 needs.

**Second grammar.** The same MDL loop run on `poly_vector_zero` solution
programs (the quadratic formula on component 0, exact rationals) learns

```
A0 := -$0 + $1 * sqrt($0^2 - 4*$2)     # monic root numerator
A1 := A0($0, -1, $1)                  # minus root
A2 := A1($0, 2/3)
A3 := A0($0, 1, $1)                   # plus root
train DL      576.0 -> 241.0
held-out DL   864.0 -> 336.0   (-61.1%)
held-out uses A3 20, A1 28
```

Every component is monic, so `b = 1` is absorbed and the learned concept is
the quadratic-formula numerator `(-b + s*sqrt(b^2-4ac))`. It is the same
kind of result as on the first grammar: a recognizable mathematical
formula emerges from compression, with a held-out description-length gain.

`scripts/second_grammar_enumerator.py` tests generation on that grammar:
enumerate exact answer expressions over the component coefficients and
constants up to a node budget, with and without the learned `A0/A1/A3`
nodes (no `sqrt` primitive without the library), and count tasks whose
acceptable common-root set is hit.

| budget K | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| without library | 0.167 | 0.167 | 0.583 | 0.583 | 0.833 | 0.833 | 1.000 | 1.000 | 1.000 |
| with library | 0.167 | 0.167 | 0.583 | 0.583 | 0.833 | **1.000** | 1.000 | 1.000 | 1.000 |

The library buys exactly one budget step (K=6). This is a weak positive and
an honest limit: the second grammar's answers are rational and already
expressible by bounded coefficient arithmetic, so `sqrt` is not needed to
hit them; the abstraction helps only where the plain expression is one node
too long. Enumerating with library (4m24s) is also the expensive path.

**Cross-grammar transfer.** Applying the library learned on one grammar to
the other grammar's held-out programs gives **zero uses and zero DL
reduction in both directions** (polyvec -> polyzero `864 -> 864`,
polyzero -> polyvec `4368 -> 4368`). The abstractions are grammar-specific:
their leaves and operators do not occur in the other language. Transfer
would need a shared program representation, not just shared combinator
syntax.

## Layout

```
generation_2/2MC/2MC3/
  README.md                  # this contract
  scripts/                   # task spec, evaluators, policy/world/value/library scripts
  corpus_*/                  # gitignored generated corpora
  training_*/                # gitignored checkpoints/logs
  models/                    # gitignored exports
```

The former 2MC3 half-integer pilot is archived under
`../2MC2/creation/pilot_2mc3/` and is not part of this phase.

## Open questions (decide before M1)

1. First wild dimension: phrasing templates, parameter ranges, or both?
2. Is symbolic grammar enumeration allowed in the v0 generator? (Yes by
   default, reported as tool-assisted; the pure-model head is the
   separate benchmark.)
3. Second grammar choice after `poly_vector_create`.
4. Compute budget per wild prompt (checker calls, wall time).

## M6 program-token policy with exact reward (2026-12-21)

`scripts/program_policy.py` generates witnesses as prefix token programs:

```
leaves  t | p | q | 0 | 1 | 2        ops  add | sub | mul | pow2
witness = <P0, P1>   (valid iff the slot counter returns to zero)
```

The policy is a masked-softmax `64->64->11` MLP (`13` outputs with the two
library tokens) over the derivation state (prompt features, component,
slots, completed-subtree coefficients, op counts, last four tokens). The
exact checker decides acceptance: both components must be nonzero and, for
`distinct = 1`, they must not be scalar multiples of each other. The
curriculum's separate zero-component rejection is now redundant belt-and-
braces.

`corpus_wild/program_policy*.json`, re-run 2026-12-23 under the corrected
contract (seed 1, masked `64->64` MLP, batch 8 prompts x group 8):

| method | val acc | test_interp | test_wild |
|---|---:|---:|---:|
| uniform-random policy (base grammar) | 0.020 | 0.000 | 0.010 |
| behavior cloning on verified seeds (40 iters) | 0.520 | 0.519 | 0.520 |
| + expert iteration (STaR, 40 iters) | 0.840 | 0.831 | 0.701 |
| + KL-anchored exact-reward GRPO (300 iters, on top of expert) | 0.840 | 0.875 | 0.672 |
| + library abstractions `A0/A1` in the grammar (40+40) | **1.000** | **1.000** | **0.863** |

All numbers are 16-sample acceptance (i.e. best-of-16 over the policy, the
same as `lancius_generate_best_of` with the exact checker as the score
callback); expert iteration is rejection-sampling self-training
(`lancius_rejection_sample` pattern). Distinct accepted witnesses per
prompt (projective classes) are 1.00/0.94/0.75 for the expert-iteration
row, 0.98/0.96/0.71 for GRPO and 1.00/1.00/0.91 for the library row; the
uniform policy reaches 0.000/0.000/0.054 under the library grammar. The
library row is the headline: M5's learned abstractions `A0(a,b)=a*t+b` and
`A1=A0*(1+t)` as grammar tokens raise wild acceptance from 0.701 (0.672
with GRPO) to **0.863** at the same token budget, with more distinct
witnesses (0.91 vs 0.71-0.75). This is the first measured loop where a
learned abstraction improves creation itself. Unique counts are lower than
the pre-fix numbers because proportional "distinct" outputs are now
rejected.

Seeds are checker-verified constructions (`p0 = q*t-p`,
`p1 = p0*(1+t)`; in the base grammar at `t0 = 0` the distinct seed is
`p0 + t^2`, because `p0 + t` would be a scalar multiple of `p0 = q*t` and
is rejected). Expert iteration samples programs, keeps only exact accepts
and retrains by cross-entropy: behavior cloning 0.52 -> expert iteration
0.84 val / 0.70 wild.

Negative result: an earlier dense verifier-shaped reward run collapsed val
acceptance. The policy-gradient routine had an inverted sign (it descended
on the reward objective); the sign is fixed and verified against finite
differences of the advantage, entropy and KL terms by
`tools/audit/test_2mc_contract.py` (`make check-2mc`). With exact 0/1
reward and a KL anchor, the 300-iteration GRPO loop trades wild accuracy
(0.701 -> 0.672) for interpolation (0.831 -> 0.875), so expert iteration
plus the library stays the recorded method. Two further bugs found while
building this: the degree-2 polynomial product was mis-indexed (it
truncated the wrong terms), and appending tokens after a complete prefix
expression composes inside its last operand rather than forming a new
subtree. Both are fixed in the script.

Honest limit: the policy learns to imitate and vary symbolic constructions;
it does not learn the arithmetic itself, and the seed program is
tool-assisted. The 0.701 base and 0.863 library wild acceptances are real
exact-checker acceptance, not a decoder-injected root.

### Stopping analysis: SPRT and conformal (2026-12-21)

Post-hoc on fresh 16-sample runs of the library policy (`sp = 0.5`, `p1 =
0.8`, `alpha = 0.05`, `beta = 0.1`; conformal cap `K` calibrated on **val**
only at `1-alpha` over all val prompts and then applied unchanged to every
split; the JSON records `conformal_calibrated_on = "val"`, so the val row is
in-sample):

| split | fixed solved | SPRT mean n | SPRT solved | SPRT false-neg | conformal K | conformal mean n | missed |
|---|---:|---:|---:|---:|---:|---:|---:|
| val | 1.000 | 7.00 | 1.000 | 0 | 1 | 1.00 | 0 |
| test_interp | 1.000 | 7.05 | 1.000 | 0 | 1 | 1.00 | 1 |
| test_wild | 0.853 | 6.84 | 0.730 | 25 | 1 | 1.00 | 16 |

`K = 1` because at least 95% of val prompts accept on the first sample.
Both schemes cut checker calls (conformal to 1.00, SPRT mean 6.8-7.0), but
both pay in false negatives, and the cost grows off-distribution: SPRT
drops the wild solved rate to 0.730 (25 prompts lost) and the val-calibrated
conformal cap misses 16 wild prompts (and 1 interp prompt). A larger K
removes misses at the cost of samples. This is the honest stopping
trade-off: with a stochastic policy that solves some prompts rarely, no
sequential test can save compute without a controlled miss rate, and a
val-calibrated conformal cap on first-accept time does not transfer its
coverage to the wild split. A conservative `p1` or a per-family cap would
trade samples back for misses.

Fisher note: the trainer's optimizer already applies the diagonal empirical
Fisher preconditioner through Adam/AdamW's second moment; a full-matrix
Fisher/K-FAC step is the remaining piece and is not implemented.

## M7 scale-equivariant representation (2026-12-21; re-run 2026-12-23)

The root condition is invariant under the joint action

```
t0 -> lambda*t0,   (a, b, c) -> (a, lambda*b, lambda^2*c)
=> a*t0^2, b*t0, c are invariant monomials
```

`scripts/scale_equivariant.py` compares a raw-scale MLP with a log-polar
(signed-log) canonicalization of those monomials and of the residual target,
then repairs `c' = c - r_hat` and lets the exact checker decide:

| representation | train residual MSE | wild repair acceptance | unique |
|---|---:|---:|---:|
| raw-scale MLP (M3 baseline) | 11.00578 | **0.000** | 0.00 |
| log-polar MLP | **0.00009** | **0.000** | 0.00 |

The equivariant coordinate improves the regression error by five orders of
magnitude, confirming that signed-log canonicalization is the right
representation for scale extrapolation. It still repairs nothing: exact
acceptance requires exact residual cancellation, and any finite-precision
predictor leaves a nonzero residual. This is the same lesson as M3 from the
other side: equivariance fixes *approximation*, but exactness has to be a
symbolic correction step, not a learned representation. The log-polar model
is therefore a useful proposal/ranking prior, not an acceptor.

### Expanded-budget rerun (2026-12-21)

Same policy, `--pretrain-iters 200 --expert-iters 20`
(`corpus_wild/program_policy_base_big.json`, `..._library_big.json`):

| grammar | val acc | test_interp | test_wild | wild unique |
|---|---:|---:|---:|---:|
| base tokens | 0.520 | 0.506 | 0.490 | 0.49 |
| library `A0/A1` | **1.000** | **1.000** | **0.877** | 0.94 |

Compared with the standard budget (pretrain 40 + expert 40: base
0.840/0.831/0.701, library 1.000/1.000/0.863), the longer pretrain with
fewer expert iterations hurts the base grammar (0.520/0.506/0.490): longer
cross-entropy pretraining on the small seed set overfits and 20 expert
iterations do not recover it. The library grammar is insensitive (val and
interp stay 1.000; wild moves 0.863 -> 0.877, within noise; wild unique
0.94), so the library advantage survives the changed budget. Stopping on
the base-big run gives fixed solved 0.500/0.506/0.539 and SPRT 0.500/0.500/
0.466; the library-big run gives fixed 1.000/1.000/0.882 and SPRT
1.000/1.000/0.848 (conformal K=16 for base-big, 0 missed; K=1 for
library-big, which misses 10 wild prompts under its cap).

## M8 activation and Newton-loss study (2026-12-22; policy rows re-run 2026-12-23)

`train_create --act tanh|relu|gelu` and the program-policy `--act` make the
hidden activation a controlled variable. Results (same shape, seed, lr,
budget per task):

Program policy on the library grammar (16-sample exact acceptance):

| activation | val | test_interp | test_wild |
|---|---:|---:|---:|
| tanh | 1.000 | 1.000 | **0.863** |
| gelu | 1.000 | 1.000 | 0.814 |
| relu | 1.000 | 1.000 | 0.647 |

World model (residual -> repair):

| activation | best val MSE | wild repair |
|---|---:|---:|
| tanh | 1.53 | 0.000 |
| relu | 1.02 | 0.000 |
| gelu | 0.60 | 0.000 |
| swish | 0.50 | 0.000 |

Pooled predicate model on corpus v2 (default thresholds):

| activation | algebra bacc/fv/l1 | calculus | linear_algebra | number_theory |
|---|---|---|---|---|
| tanh | **0.9975/0.005/0.976** | **0.9962/0.008/0.973** | **0.9951/0.009/0.962** | **0.9991/0.002/0.985** |
| relu | 0.9657/0.060/0.914 | 0.9594/0.070/0.798 | 0.9522/0.079/0.803 | 0.9701/0.055/0.846 |
| gelu | 0.9250/0.015/0.995 | 0.9225/0.020/1.000 | 0.8872/0.032/0.996 | 0.9475/0.019/0.989 |

The "ReLU moment" hypothesis is **not supported**: ReLU is the worst of the
three on false-valid for the predicate model and on wild acceptance for the
policy. GELU trades a lot of balanced accuracy for much higher label-1
recall and lower false-valid than ReLU, but tanh still dominates on the gate
metrics. No activation repairs a single exact witness in the world model.

**Newton-normalized loss.** Training the world model on
`r / ||d r / d coef||` (scale-invariant distance to the solution manifold)
lowers val MSE to **0.0065** (raw target: 1.53) with export maxrel
`6.65e-16`, but wild repair stays **0.000**. Better conditioning, same
exactness wall.

## M9 e-graph memory prototype (2026-12-22)

`scripts/egraph_enumerator.py` enumerates polynomial terms over leaves
`{t,0,1}` with add/mul by node size, adds them to an e-graph with
congruence closure under commutativity, associativity and distributivity,
and counts equivalence classes:

| K | raw terms | e-classes | compression |
|---:|---:|---:|---:|
| 3 | 21 | 15 | 1.40 |
| 5 | 237 | 68 | 3.49 |
| 7 | 3477 | 345 | **10.08** |

At the same term budget the e-graph memory holds 10x fewer objects because
mathematically equivalent terms share a class. That is the concrete case for
e-graph-structured memory over a token KV cache: dedup is not a heuristic,
it is congruence closure. It is a prototype (no learned rewrite order and no
extraction policy yet).

## M10 semantic loss / t-norm decoder (2026-12-22)

`scripts/semantic_loss_2mc2_pred.py` derives the class formula of the exact
I6 label rule by enumerating the 2^7 bit assignments, relaxes the model's
predicate outputs with a t-norm (product or Łukasiewicz) while context bits
stay exact, and compares the circuit decoder with the current pipeline
(threshold 0.5 -> exact oracle rule). No training.

Algebra, pooled-small v2 model:

| decoder | bacc | false-valid | label-1 recall | semantic logloss |
|---|---:|---:|---:|---:|
| threshold + oracle | 0.9975 | 0.0049 | 0.9761 | — |
| product t-norm | 0.9973 | 0.0053 | 0.9785 | 0.0235 (BCE 0.0231) |
| Łukasiewicz | **0.9981** | **0.0038** | 0.9761 | 0.0805 |

Calculus/linear_algebra/number_theory under the product t-norm are a wash or
slightly worse (e.g. calculus bacc 0.9948 vs 0.9962, false-valid 0.0104 vs
0.0076). On the weak scratch algebra model the circuit decoder is also worse
(0.9749 vs 0.9817 bacc). So the t-norm decoder is not the unlock when the
predicates are already accurate; Łukasiewicz slightly improves gate metrics
on algebra but has much worse log-loss. Training *with* semantic loss (rather
than decoding with it) remains untested and would need a new loss op.

### Semantic loss as a training objective (A/B)

`scripts/train_semantic_ab.py` trains the same `65->128->128->3` MLP on the
same data, seed and optimizer with either predicate BCE or the product
t-norm semantic loss over the exact label rule (context bits exact). Test
metrics from thresholded predicates:

| family | BCE bacc / fv / l1 | semantic bacc / fv / l1 |
|---|---|---|
| algebra | **0.9972 / 0.0042 / 0.988** | 0.9967 / 0.0046 / 0.978 |
| calculus | **0.9714 / 0.0151 / 0.908** | 0.9550 / 0.0165 / 0.901 |
| linear_algebra | **0.9879 / 0.0212 / 0.919** | 0.9834 / 0.0233 / 0.863 |
| number_theory | **0.9838 / 0.0112 / 0.985** | 0.9674 / **0.0056** / 0.981 |

The circuit objective does not beat plain BCE (it is worse on 3 of 4 families;
number_theory trades bacc for false-valid). Combined with the decoder study,
semantic loss is a no-go for this task in both forms: t-norm structure does
not add information the three predicate targets don't already carry.
