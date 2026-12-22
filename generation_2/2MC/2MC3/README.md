# 2MC3 - wild, on-the-fly creation

Status: **M1 floor measured (2026-12-20)**; M2 (learned proposal) not
started. `2MC2` recreates calibrated predicate rows and scores fixed-corpus
witnesses; 2MC3 is the phase where the model has to *construct* a valid
object for a prompt it has never seen, with the exact checker as the only
acceptance oracle.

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

| split | rule |
|---|---|
| train | seen denominators/magnitudes, seen phrasing templates |
| val | held-out parameter groups, seen templates |
| test_interp | unseen denominators / magnitudes, seen templates |
| test_wild | unseen phrasing templates and/or unseen grammar combinations |
| test_adversarial | near-miss prompts (distinct bit flipped, off-by-one t0, unsupported forms) |

No parameter set, template or witness appears in two splits. The wild
split is the headline; interpolation is reported only for comparison.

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
  (done: `scripts/eval_wild_generator.py`).
- **M2** learned proposal/value head; ablation vs M1 at equal checker budget
  (value head v0 measured: mixed, see below).
- **M3** checker world model + repair, wild/adversarial stress
  (measured: MLP world model fails, linear world model and exact repair
  succeed, see below).
- **M4** second grammar (`poly_vector_zero` common-root task; measured:
  exact solver 1.000, bounded pure grid 1.000 seen / 0.250 interp / 0.000
  wild, see below).
- **M5** program representation + MDL library learning (measured: 4
  abstractions, held-out description length -51.4%, see below).
- **M6** program-token policy with the exact checker in the loop
  (measured: 0.56 val / 0.49 wild exact acceptance vs 0.00/0.02 uniform;
  dense-reward GRPO collapsed, expert iteration was kept, see below).

## M1 results (2026-12-20, exact checker, 64/2048 proposal budgets)

`corpus_wild/m1_floor.json`; `root` = tool-assisted factor proposal
`(q*t-p)*(m*t+n)` (uses prompt parameters), `grid` = pure expanded
integer-coefficient proposal from `[-2,2]^9` (never reads the prompt).

| split | n | root solved | root unique | grid solved | grid unique | grid multi-witness |
|---|---:|---:|---:|---:|---:|---:|
| train | 100 | 1.000 | 24.00 | 0.600 | 2.90 | 0.200 |
| val | 50 | 1.000 | 24.00 | 0.600 | 2.90 | 0.200 |
| test_interp | 160 | 1.000 | 24.00 | 0.575 | 2.52 | 0.150 |
| test_wild | 204 | 1.000 | 24.00 | 0.559 | 6.76 | 0.118 |
| test_adversarial | 31 | 0.903 (fail-closed 1.0) | 21.68 | 0.645 | 25.23 | 0.387 |

Read honestly:

- The root proposal solves 100% at the first proposal by construction; it
  is a coverage/diversity probe, not a creation score. It finds many
  non-canonical witnesses (canonical-first rate 0.0), which is what the
  diversity metric is for.
- The pure grid proposal is the real neural-substrate floor: ~56-60%
  solved with a handful of unique witnesses. It *cannot* solve large
  denominators: an integer coefficient set bounded by 2 can only have
  roots `p/q` with `q | leading coefficient`, so huge-`q` prompts are
  unrepresentable. That is an expressivity limit, not a training failure.
- Adversarial unsupported prompts (`sqrt(2)`, `pi`, `1/0`) fail closed in
  both modes (no fabricated witness), as required.

Next (M2): a learned proposal/value head over the same candidate grammar,
compared with the grid floor at equal checker budget; the value head must
rank promising candidates because the grid is too sparse to enumerate.

## M2 value head (2026-12-20, mixed)

`scripts/gen_value_corpus.py` labels pure grid candidates with the exact
checker (FEAT 10 = 4 prompt + 6 coefficients, OUT 1) and
`scripts/eval_value_search.py` ranks a 2048-candidate pool by the value
head, exact-checks the top 64, and compares with complexity order at the
same budget (4,929-param `10->64->64->1` BCE model).

| run | split | value solved / unique | baseline solved / unique |
|---|---|---:|---:|
| v0 (256 cands, 0.85% pos) | test_wild | 0.103 / 1.40 | 0.559 / 1.74 |
| balanced (1024 cands, pos x8) | train | 0.500 / 1.92 | 0.540 / 0.98 |
| balanced | test_interp | 0.487 / 1.79 | 0.537 / 0.95 |
| balanced | test_wild | 0.338 / 0.91 | 0.559 / 1.74 |

The naive value head is much worse than enumeration. With positive
oversampling it trades a little solved rate for roughly twice the distinct
witnesses in-distribution, but it still loses on the wild split: it has not
learned the large-denominator arithmetic and over-ranks its training
distribution. This is a negative OOD result for M2 v0, not a win; the next
attempt needs scale-aware features (or a checker world model) rather than a
wider MLP.

## M3 checker world model + repair (2026-12-20)

`scripts/gen_world_corpus.py` builds a world-model corpus: 4 prompt
features + 6 coefficients + scale-aware interactions `[a0*t0^2, b0*t0,
a1*t0^2, b1*t0]`, target = exact residuals `(r0, r1)` (FEAT 14, OUT 2).
`scripts/eval_world_repair.py` proposes `(a0,b0,a1,b1)`, predicts residuals,
repairs `c = -r_hat`, and lets the exact checker decide. References: exact
symbolic repair and no repair.

| method | split | solved | unique | first |
|---|---|---:|---:|---:|
| MLP world (`14->64->64->2`, 5,250 params) | test_wild | **0.000** | 0.00 | — |
| MLP world + linear skip (`--skip`, 5,280 params) | test_wild | **0.000** | 0.00 | — |
| exact symbolic repair | test_wild | 1.000 | 27.02 | 1.32 |
| OLS world model (closed form) | test_wild | **1.000** | 15.97 | 1.50 |

The MLP world model reaches val residual MSE 1.53 (raw units) and repairs
**nothing**: residual cancellation needs near-exact prediction, and the
normalized tanh MLP does not deliver it on extrapolated magnitudes. Adding
the linear skip path (`train_create --skip`, checkpoint v2 `CR8D`,
backward-compatible with v1) cuts val MSE to 0.233 but test MSE explodes
(1.27e14) on huge-`t0` extrapolation and repair is still 0.000. The
diagnostic least-squares fit on the same features recovers the relation
exactly (weights 1 on `c0, a0*t0^2, b0*t0` and `c1, a1*t0^2, b1*t0`,
everything else ~1e-15) and solves 204/204 wild tasks. So the interaction
features are sufficient; the failure is the MLP's ability to represent an
exact linear map at scale (spectral bias / tanh saturation), and a skip
connection improves the fit but not enough for exactness. Exact symbolic
repair is the declared tool-assisted ceiling (100%) and is not a creation
score.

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
  scripts/                   # task spec, generator, eval (to be added)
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

The policy is a masked-softmax `64->64->11` MLP over the derivation state
(prompt features, component, slots, completed-subtree coefficients, op
counts, last four tokens). The exact checker decides acceptance; the
curriculum rejects trivial zero-polynomial witnesses (the contract itself
still accepts them).

| method | val acc | test_interp | test_wild |
|---|---:|---:|---:|
| uniform-random policy | 0.000 | 0.000 | 0.020 |
| behavior cloning on verified seeds | 0.580 | — | — |
| + expert iteration (STaR) | 0.560 | 0.537 | 0.490 |
| + KL-anchored exact-reward GRPO | 0.620 | 0.588 | 0.446 |
| + library abstractions `A0/A1` in the grammar | **1.000** | **1.000** | **0.863** |

All numbers are 16-sample acceptance (i.e. best-of-16 over the policy, the
same as `lancius_generate_best_of` with the exact checker as the score
callback); expert iteration is rejection-sampling self-training
(`lancius_rejection_sample` pattern). The library row is the headline: M5's
learned abstractions `A0(a,b)=a*t+b` and `A1=A0*(1+t)` as grammar tokens
raise wild acceptance from 0.446-0.490 to **0.863** at the same token
budget, with more distinct witnesses (1.17-1.52 vs ~0.6). This is the first
measured loop where a learned abstraction improves creation itself.

Seeds are checker-verified constructions (`p0 = q*t-p`,
`p1 = p0*(1+t)`, or `p0+t` when `t0=0`). Expert iteration samples programs,
keeps only exact accepts, and retrains by cross-entropy. It plateaus at
~0.6 acceptance with ~1 distinct witness per solved prompt.

Negative result: GRPO with a dense verifier-shaped reward drove val
acceptance from 0.54 to **0.00**. With exact 0/1 reward, a KL anchor to the
BC policy and clipped advantages it no longer collapses, but it only ties
the expert-iteration policy (0.62/0.588/0.446), so expert iteration plus the
library is the recorded method. Two real bugs were found while
building this: the degree-2 polynomial product was mis-indexed (it
truncated the wrong terms), and appending tokens after a complete prefix
expression composes inside its last operand rather than forming a new
subtree. Both are fixed in the script.

Honest limit: the policy learns to imitate and vary symbolic constructions;
it does not learn the arithmetic itself, and the seed program is
tool-assisted. The 0.49 wild acceptance is real exact-checker acceptance,
not a decoder-injected root.

### Stopping analysis: SPRT and conformal (2026-12-21)

Post-hoc on fresh 16-sample runs of the library policy (`sp = 0.5`, `p1 =
0.8`, `alpha = 0.05`, `beta = 0.1`; conformal cap `K` = first-accept quantile
at `1-alpha` on val):

| split | fixed solved | SPRT mean n | SPRT solved | SPRT false-neg | conformal K | conformal mean n | missed |
|---|---:|---:|---:|---:|---:|---:|---:|
| val | 1.000 | 8.76 | 1.000 | 0 | 2 | 1.10 | 1 |
| test_interp | 1.000 | 9.14 | 0.956 | 7 | 2 | 1.06 | 3 |
| test_wild | 0.853 | 8.26 | 0.588 | 54 | 7 | 2.53 | 8 |

Both schemes roughly halve or better the checker calls, but both pay in false
negatives, and the cost explodes off-distribution: SPRT drops wild solved
rate to 0.588 (54 prompts lost) and the conformal cap calibrated on val
(K=2) misses 8 wild prompts. This is the honest stopping trade-off: with a
stochastic policy that solves some prompts rarely, no sequential test can
save compute without a controlled miss rate, and val-calibrated conformal
coverage does not transfer to the wild split. A conservative `p1` or a
per-family cap would trade samples back for misses.

Fisher note: the trainer's optimizer already applies the diagonal empirical
Fisher preconditioner through Adam/AdamW's second moment; a full-matrix
Fisher/K-FAC step is the remaining piece and is not implemented.

## M7 scale-equivariant representation (2026-12-21)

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
| raw-scale MLP (M3 baseline) | 1.25680 | **0.000** | 0.00 |
| log-polar MLP | **0.00011** | **0.000** | 0.00 |

The equivariant coordinate improves the regression error by four orders of
magnitude, confirming that signed-log canonicalization is the right
representation for scale extrapolation. It still repairs nothing: exact
acceptance requires exact residual cancellation, and any finite-precision
predictor leaves a nonzero residual. This is the same lesson as M3 from the
other side: equivariance fixes *approximation*, but exactness has to be a
symbolic correction step, not a learned representation. The log-polar model
is therefore a useful proposal/ranking prior, not an acceptor.

### Expanded-budget rerun (2026-12-21)

Same policy, `--pretrain-iters 200 --expert-iters 20`:

| grammar | val acc | test_interp | test_wild | wild unique |
|---|---:|---:|---:|---:|
| base tokens | 0.720 | 0.688 | 0.642 | ~1.0 |
| library `A0/A1` | **1.000** | **1.000** | **0.858** | 0.98 |

More budget raises the base grammar substantially (wild 0.49 -> 0.64) but
barely moves the library grammar (0.863 -> 0.858, within noise) while
reducing witness diversity (unique 1.17-1.52 -> ~1.0). The library advantage
survives a 2.5x budget increase on both sides; extra training mostly
sharpens the policy rather than finding new witnesses.

## M8 activation and Newton-loss study (2026-12-22)

`train_create --act tanh|relu|gelu` and the program-policy `--act` make the
hidden activation a controlled variable. Results (same shape, seed, lr,
budget per task):

Program policy on the library grammar (16-sample exact acceptance):

| activation | val | test_interp | test_wild |
|---|---:|---:|---:|
| tanh | 1.000 | 1.000 | **0.863** |
| gelu | 1.000 | 1.000 | 0.755 |
| relu | 1.000 | 1.000 | 0.716 |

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
