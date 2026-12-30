# 2MC5 — shared exact language and small creation policies

Status: **N0–N5 landed (2026-12-23)**. All milestones in the plan ran
(N0 miss analysis, N1 language + checkers, N2 state-MLP, N3 program
transformer, N4 library transfer and diversity, N5 checker-in-the-loop
round trip). Next: 2M8 bridge integration and live replay (needs Ollama,
same as 2MC4 P3; not started). Everything here is uncommitted working-tree
work under the 2MC series rules: exact checkers decide acceptance,
tool-assisted results are declared, and artifacts (`corpus_5/`,
checkpoints) are gitignored.

## Why these choices (measured, 2MC1–2MC4)

- Capacity is not the bottleneck: the 1.647M predicate model beats the
  29.66M model on most families (2MC2).
- Small policies work with the checker in the loop: a ~9k-parameter
  `64->64->11` MLP reached 0.84 val / 0.70 wild, and **0.863 wild with
  learned library tokens** (2MC3 M6).
- Neural networks do not do exact arithmetic: learned residual models
  repair 0.000 wild prompts even with 5 orders lower MSE (2MC3 M3/M7);
  exactness came from exact symbolic repair (2MC4: round 0 = 0.000,
  final = 1.000).
- Learned abstractions help search: 4 MDL abstractions, -51.4% held-out
  description length, ~2.5x bounded-enumerator coverage (2MC3 M5). They
  did not transfer across the two 2MC3 grammars.
- Exact 0/1 GRPO did not beat expert iteration; semantic loss did not
  beat BCE; tanh was the best activation.

## The 2MC5 bet

One small policy over one shared typed exact expression language, with
MDL library tokens and the exact checker in the loop. The model proposes
structure and library choices; exact rational arithmetic and the checker
decide. Do not ask a neural net to do exact arithmetic.

### Shared language (`scripts/lang5.py`)

Prefix token language with exact `Fraction` semantics (no float decides
acceptance):

```
leaves  0 1 2 | task parameter leaves (env) | t (polynomial tasks)
ops     add sub mul pow2 | div (exact, b != 0) | sqrt (exact rational root)
library A0(a,b) = a*t + b        A1(a,b) = A0(a,b)*(1+t)   (2MC3 M5)
```

Polynomial evaluation truncates at degree 2 and returns exact
`(c2, c1, c0)` triples; scalar evaluation returns an exact `Fraction`.
Both modes share token names and one interpreter. A 512-bit size guard
raises `ValueError` for oversized rationals at every operator and at the
output. `div 1 0`, `sqrt` of a non-square or negative number,
unknown/trailing tokens all fail closed. Known duplication: G1/G2 wrap
the real 2MC3 modules (`polyvec_common`, `poly_vector_zero`); G3/G4 and
the shared interpreter are new here, and 2MC3 is not yet ported onto
`lang5`.

### Four exact-checker grammars (frozen 2026-12-23)

| grammar | witness | exact acceptance | train / val / interp / wild / adv |
|---|---|---|---:|
| `poly_vector_create` | pair of quadratics `p0, p1` | real 2MC2/2MC3 checker (`polyvec_common.check_candidate`): nonzero components, `p(t0)=0`, non-proportional when distinct | 100 / 50 / 160 / 204 / 31 |
| `poly_vector_zero` | rational `t` | real 2MC1 extractor acceptable set: `t` is a common root of both prompt quadratics | 32 / 16 / 16 / 32 / 0 |
| `poly_vector_value` (new) | pair of quadratics `p0, p1` | exact: both nonzero, `p0(t0)=u`, `p1(t0)=v`, non-proportional when distinct | 40 / 18 / 24 / 40 / 0 |
| `matrix_spectrum` (new) | rational 2x2 matrix `(a,b,c,d)` | exact: `a+d = trace`, `a*d-b*c = det`, `b != 0`, `c != 0` | 20 / 9 / 9 / 20 / 0 |

821 tasks in total; every prompt is re-parsed and audited to its spec
(0 failures); 722 declared tool-assisted expert programs are accepted by
the exact checkers. `poly_vector_value` generalizes G1 from value 0 to
arbitrary rational values `u, v`; `matrix_spectrum` is the second new
task type (construct a 2x2 matrix with prescribed trace and determinant,
nonzero off-diagonal entries; companion matrix `[[0, -D], [1, T]]` is
the declared expert). Every non-adversarial task except the G2 value
tasks has an expert program (722 of 821; G2 has no program seed yet, and
the 3 adversarial prompts have no spec or expert).

New prompts use explicit rational arguments (`p(5/2) = 1`,
`trace T = 5/2`, `determinant D = -2`) and a small keyword parser. G3/G4
reject `sqrt(2)`, `1/0`, malformed prompts and negative/contradictory
requests ("may be scalar multiples", "need not be distinct", "entry must
be zero", "may be zero") with fail-closed probes in the gate.

Splits are honest and differ by grammar:

- **G3/G4 (new) are strict**: each parameter group belongs to exactly one
  split (`seen` -> train, `val` -> val, `interp` -> test_interp,
  `extrap` -> test_wild). Wild uses only unseen templates on the
  held-out `extrap` group (large and huge rationals: `-60`, `41`, `31/7`,
  `999983/1000`, `-12345/17` for G3; `-60`, `41`, `31/7`, `1000000/101`,
  `-13/101` x large determinants for G4). Each spec is used by exactly one
  task, so there are no correlated duplicate specs inside wild either.
  The gate checks prompt-text disjointness, G3/G4 spec-level
  disjointness and uniqueness, and the wild-group rule.
- **G1/G2 (inherited 2MC3 tasks) are NOT spec-disjoint**: they keep the
  2MC3 template x parameter-group split. No prompt text crosses a split,
  but parameter groups are shared by design (`seen` in train/val/interp,
  `interp` in interp and wild, `huge`/`zero` in wild and adversarial).
  The 2MC3 README now states this accurately. Wild for G1 is therefore
  unseen templates plus partly unseen parameter groups, not a clean
  extrapolation test.

### Gate

`tools/audit/test_2mc5_contract.py` is run by both `make check-2mc` and
`make check` (with `test_2mc_contract.py`; total 1201 + 113 = 1314
checks). It covers: interpreter exactness and fail-closed errors, 512-bit
size guard, prefix splitter, frozen task counts, prompt parse audits,
prompt-text split leak, G3/G4 spec disjointness/uniqueness and wild-group
rule, G2 acceptable set recomputed from the prompt via `PZ.acceptable`
(the spec stores only `t0`; no cached set), all 722 expert programs,
checker semantics, direct independent oracle sweeps for G3 (288
witnesses) and an independent Cayley-Hamilton oracle
(`M^2 - T*M + D*I = 0`) for G4 (1125 witnesses), `policy5` plumbing
(teacher-state length, feature dimension, target-in-mask, rollout shape),
and the N3/N4/N5 scripts: all declared expert forms (incl. the two-seed
forms) accepted, transformer parameter count in 0.3M–1.0M for both new
grammars, context-token ids, batched sampling and teacher batches,
library anti-unification/rewrite/DL sanity, uniform-sampler samples where
`accepted` implies a checker-accepted witness with the matching key,
allowed-token/next-state and completed-stream mask checks, round-trip
checker-vs-oracle agreement and `lang5.check_residual`, declared symbolic
repair of the zero draft, a proportional distinct draft and the G4 `K=0`
branch, the D=-1/D=-2 two-seed expert-form fallback, and one grid round
trip on G3 wild.

## N0 — error analysis of the 2MC3 library policy (2026-12-23)

`scripts/analyze_policy_misses.py` loads the recorded library policy
(`program_policy.py --library --pretrain-iters 40 --expert-iters 40
--seed 1`, checkpoint support added: `--save-ckpt` / `--load-ckpt`) and
classifies every sample on the 2MC3 wild tasks (`corpus_wild/
policy_library_seed1.npz`, sampling seed 20261223; artifact
`corpus_5/miss_analysis.json`). Reproduction on this fresh sampling seed
is 0.838 wild solved (the recorded run is 0.863; 16-sample sampling
noise).

Per-sample categories, test_wild (n = 204 prompts x 16 samples):

| category | share |
|---|---:|
| accepted | 0.7322 |
| wrong_value (complete witness, residual != 0) | **0.2598** |
| proportional (distinct=1, scalar multiple) | 0.0040 |
| zero_component | 0.0037 |
| invalid_or_overflow | 0.0003 |

Solved rate by parameter group: **seen-zero 1.000 (18), interp 1.000
(90), extrap 0.875 (72), huge 0.000 (24)**. By sign of `t0`: negative
0.756, positive/zero 0.889. By distinct: 0.843 (d=0), 0.833 (d=1). By
template: 0.809–0.853 (no template effect beyond the huge prompts).

Of the 33 prompts missed in 16 samples, **6 are solved with 64 extra
samples and 27 are never solved**. All 33 misses are large-magnitude
prompts: 24 are huge-prompt tasks (`t0 = 999983/1000`, `-12345/17`,
`-1000000/101`, `13/101`; all 24 missed in the 16-sample window), 6 are
the `t0 = -60` tasks, 2 are `t0 = 41` and 1 is `t0 = -31`. The 6 late
solves are 2 of `-60`, 2 of `41`, 1 of `-31` and 1 huge prompt. The
dominant failure is a syntactically
complete, checker-rejected witness with a wrong residual (`wrong_value`
= 26% of all wild samples); zero and proportional outputs are < 1%.

Conclusion: the remaining 2MC3 gap is **not** search budget, grammar, or
zero-vector cheating. It is magnitude extrapolation of the learned
policy's token choice, plus a lack of witness diversity. 2MC5 therefore
keeps exact arithmetic in the interpreter and targets representation
(signed-log prompt features), wide parameter-range training, and
library/abstraction composition.

## N2 — state-MLP baseline on the new grammars (2026-12-23)

`scripts/policy5.py`: same training shape as 2MC3 M6 for the new grammars
(behaviour cloning on declared expert seeds 40 iters, then STaR-style
expert iteration 40 iters, batch 8 prompts x group 8, tanh MLP
`NIN -> 64 -> 64 -> |VOCAB|`, lr 0.01, Adam; exact checker is the only
acceptance test). 16 samples/prompt; 3 seeds (1, 2, 3); artifacts
`corpus_5/policy5_<grammar>_seed<k>.json`.

| grammar | params | split | policy accepted (3 seeds) | unique witness | uniform-random wild |
|---|---:|---|---:|---:|---:|
| `poly_vector_value` | 10,575 | train | 0.975, 1.000, 1.000 | 1.07–1.18 | — |
| | | val | 1.000, 1.000, 1.000 | 1.11–1.33 | — |
| | | test_interp | 1.000, 1.000, 1.000 | 1.00–1.17 | — |
| | | test_wild | 0.400, 0.325, 0.475 (mean 0.400) | 0.38–0.57 | 0.025–0.075 |
| `matrix_spectrum` | 9,291 | train | 1.000, 1.000, 1.000 | 1.00 | — |
| | | val | 1.000, 1.000, 1.000 | 1.00 | — |
| | | test_interp | 1.000, 1.000, 1.000 | 1.00 | — |
| | | test_wild | 0.850, 1.000, 0.900 (mean 0.917) | 0.85–1.00 | 0.000 |

Read honestly (wild = strict held-out extrap group, unseen templates):

- **The earlier 0.980 / 1.000 wild numbers were inflated by split overlap**
  (wild reused seen/val/interp specs). After fixing the splits, the
  honest baseline is **0.400 for G3 and 0.917 for G4** (3 seeds).
- G3 `poly_vector_value` fails on the largest extrapolation values: seed
  1 solves 4/4 prompts at `t0 = -60`, 3/4 at `31/7`, 1–2/4 at `41`, and
  **0/4 at `t0 = 999983/1000` and `-12345/17`** on either template. This
  repeats the N0 finding: the remaining wall is magnitude extrapolation
  of learned token choices, not search or grammar. val and interp are
  1.000, so the model interpolates but does not extrapolate.
- G4 `matrix_spectrum` mostly extrapolates (0.917 mean); the 0.850 seed
  misses one huge-trace prompt. The companion-matrix construction is a
  single short formula and the policy learns it; uniform random reaches
  0.000.
- This is a baseline, not a creation claim. G3 prompts expose `u` and `v`
  as literal leaves and the expert `A0(q,np)+u` is short; G4 exposes
  `tr` and `det` and the companion matrix is direct. Uniform random
  reaches almost nothing (0.000–0.075), so the acceptance signal is
  learned. Unique witness per prompt is ~1.0: diversity is still
  missing and needs a novelty term or a richer library.
- These numbers are not comparable to 2MC3 G1 wild 0.863: the grammars,
  splits and witness spaces differ.

## N3 — small program transformer (2026-12-23)

`scripts/transformer5.py`: sequence policy over the same prefix token
language with causal self-attention (4 layers, d=128, 4 heads, ffn=256,
context 35/67 tokens): **539,023 parameters** (G3) and **542,091** (G4).
Input context is one special token (`<G3_D0>`, `<G3_D1>`, `<G4>`) followed
by the prefix tokens emitted so far; output is the flat token stream of all
components. The transformer receives **no numeric prompt features**: the
interpreter binds leaf tokens to exact Fractions, so the network only
proposes structure and library tokens. A prefix-completion mask keeps every
prefix completable within 16 tokens per component; the exact checker in
`lang5.py` is the only acceptance test.

Same budget as N2: 40 behaviour-cloning iters (batch 8 prompts) + 40 expert
iters (batch 8 prompts x group 8 rollouts), 16 samples/prompt, seeds 1–3,
`--threads 1` for bit-reproducible runs (`--threads 8` makes CPU float
reduction order vary between runs). Artifacts
`corpus_5/transformer5_<grammar>_seed<k>.{json,pt}`.

| grammar | params | split | policy accepted (3 seeds) | unique witness | uniform-random wild |
|---|---:|---|---:|---:|---:|
| `poly_vector_value` | 539,023 | train | 1.000, 1.000, 1.000 | 1.00–1.77 | — |
| | | val | 1.000, 1.000, 1.000 | 1.00–1.78 | — |
| | | test_interp | 1.000, 1.000, 1.000 | 1.00–1.83 | — |
| | | test_wild | 1.000, 1.000, 1.000 | 1.02, 1.82, 1.00 | 0.050, 0.025, 0.050 |
| `matrix_spectrum` | 542,091 | train | 1.000, 1.000, 1.000 | 1.00 | — |
| | | val | 1.000, 1.000, 1.000 | 1.00 | — |
| | | test_interp | 1.000, 1.000, 1.000 | 1.00 | — |
| | | test_wild | 1.000, 1.000, 1.000 | 1.00, 1.00, 1.00 | 0.000, 0.000, 0.000 |

Read honestly:

- Both grammars reach 1.000 on every split and seed, including strict wild
  (unseen templates on the held-out extrap group), in about 8–12 s per
  run. This clears the 0.90 pure-neural wild gate on the new grammars.
- Why it beats N2 on G3 wild (0.400 → 1.000): the N2 state-MLP receives
  signed-log prompt magnitudes, and its token choices drift for huge `t0`.
  The transformer sees only token structure plus the distinct-flag context
  token and leaves numeric values to the interpreter. The learned policy
  is therefore magnitude-invariant: it proposes the same construction for
  `t0 = 1/2` and `t0 = 999983/1000`. That is the intended 2MC5 bet (model
  proposes structure, exact arithmetic decides), not a creation claim: the
  prompts expose leaves `u, v` (G3) and `tr, det` (G4), and the expert
  forms are short.
- Diversity with one expert form is weak on G4 and variable on G3 (unique
  1.00–1.82; mean 1.28 on G3 wild, 1.00 on G4 wild).

## N4 — library transfer and diversity (2026-12-23)

### MDL library transfer (`scripts/library_transfer5.py`)

One symbolic typed term language (`('v',)`, `('leaf', name)`, rational
constants, `add/sub/mul/pow2`; `('lib', name, args...)` after rewriting).
Same MDL learner as 2MC3 M5 (anti-unify pairs of subterms, keep an
abstraction only if total DL drops; `--lam 1.0 --pairs 400
--max-abstractions 4 --seed 1`). G1 programs use their numeric constants
(as in 2MC3 M5); G3/G4 programs use symbolic env leaves. Artifact
`corpus_5/library_transfer5.json`.

| direction | learned library (4 max) | source train DL | target held-out DL | reduction | target uses |
|---|---|---:|---:|---:|---|
| **g1 -> g3** | `A0:=(($0 * t) + $1)`, `A1:=(A0($0,$1) * (1 + t))`, `A2:=A0($0,-4)`, `A3:=A0($0,2)` | 1200.0 → 558.0 | 1024.0 → 640.0 | **37.5%** | A0 96, A1 32 |
| g1 -> g4 | same polynomial library | 1200.0 → 558.0 | 174.0 → 174.0 | 0.0% | none |
| g3 -> g1 | `A0:=(((q * t) + np) + $0)`, `A1:=(($0 * $1) + $2)` | 640.0 → 332.0 | 4368.0 → 3640.0 | 16.7% | A1 728 |
| g1 -> g1 (self) | same library as g1 -> g3 | 1200.0 → 558.0 | 4368.0 → 2124.0 | 51.4% | all four |
| g3 -> g3 (self) | same library as g3 -> g1 | 640.0 → 332.0 | 1024.0 → 512.0 | 50.0% | A0 96, A1 32 |

Read honestly:

- **G1 → G3 is the positive cross-grammar transfer**: the library learned on
  poly_vector_create train programs contains the intended macros
  `A0(a,b)=a*t+b` and `A1=A0*(1+t)`; applied to held-out poly_vector_value
  programs, the description length drops 37.5% and both macros are used.
- `A2=A0($0,-4)` and `A3=A0($0,2)` are constant-specific overfit abstractions
  from the G1 `seen` group; they are reported, not hidden, and are unused on
  G3. Self-transfer g1 -> g1 (51.4%) matches the 2MC3 M5 number.
- **G1 → G4 is an explicit negative transfer**: 0 uses and 0.0% reduction;
  the scalar matrix grammar has no polynomial subterms.
- G3 → G1 gives 16.7%, but only through the generic pattern
  `(($0 * $1) + $2)` wrapping every add-of-mul; the G3-trained `A0` is tied to
  the literal leaves `q, np` and does not match G1's numeric constants. This
  is partial, not a clean macro transfer.
- Scope: transfer is measured on the declared-expert programs (the G1/G3
  expert terms), not on policy-emitted programs. The term engine in
  `library_transfer5.py` is a standalone fork of 2MC3 `program_library.py`
  extended with `leaf`/`sub` atoms; the two engines are not yet unified
  (2MC3 is left untouched so its recorded results stay stable).

### Diversity (`--two-seeds`)

`transformer5.py --two-seeds` gives every G3/G4 task two declared
checker-verified expert forms (G3: `(A0+u, A0/A1+v)` and the swapped
`(A1+u, A0+v)`; G4: companion `[[0,-D],[1,T]]` and its transpose
`[[0,1],[-D,T]]`; a scaled third form `[[0,2],[-D/2,T]]` is appended only
if the two coincide, i.e. `D = -1`, which no task in the current splits
has). Same budget and seeds; artifacts
`corpus_5/transformer5_<grammar>_seed<k>_two.{json,pt}`.

| grammar | wild accepted (3 seeds) | wild unique witnesses | wild prompts with >= 2 distinct witnesses (16 samples) |
|---|---:|---|---|
| `poly_vector_value` | 1.000, 1.000, 1.000 | 2.12, 1.30, 2.85 (mean 2.09) | 0.85, 0.25, 1.00 (mean 0.70) |
| `matrix_spectrum` | 1.000, 1.000, 1.000 | 2.00, 2.00, 1.45 (mean 1.82) | 1.00, 1.00, 0.45 (mean 0.82) |

Read honestly:

- The diversity gate (at least 2 distinct accepted witnesses on >= 50% of
  wild prompts) is met in 4 of 6 runs (2 of 3 seeds for each grammar), not
  in every seed. It is met by a **richer declared seed set** (two
  checker-verified expert forms), not by novelty search or RL; G3 sometimes
  exceeds 2 unique witnesses because the model mixes A0/A1 forms across the
  two components. A novelty term / top-k ranker is still open.

## N5 — checker-in-the-loop round trip (2026-12-23)

`scripts/roundtrip5.py`: same propose -> verify -> revise contract as 2MC4
P0 on the two new grammars
(`corpus_5/roundtrip5_<proposer>_<grammar>.json`). Round 0 = 16 pure
proposals -> exact checker (`n0=16`); revision picks the draft with the
smallest exact residual (from `lang5.check_residual`, the residual behind
the G3/G4 checker; acceptance stays `lang5.check_witness`) and applies the
**declared exact symbolic repair**
(G3: subtract `p(t0)-u`, `q(t0)-v` from the constant terms;
replace a zero component by `(t-t0)+value`; break proportionality with
`(t-t0)` or `(t^2-t0^2)`. G4: set `d = T - a`, `K = a*(T-a) - D`; if `K=0`
pick the first `a` in `(0, 1, 2, 1/2, -1)` with `K != 0`; set `b = b0` or
`1` and `c = K/b`). Acceptance is only the exact checker; false
accepts/rejects are counted against independent oracles (direct fraction
equations for G3, Cayley-Hamilton `M^2 - T*M + D*I = 0` for G4). All runs
had **0 false accepts and 0 false rejects**.

| grammar | proposer | split | round 0 | final | rounds (revised) | mean calls | unique |
|---|---|---|---:|---:|---:|---:|---:|
| `poly_vector_value` | grid | train / val / interp / wild | 0.000 / 0.000 / 0.000 / 0.000 | 1.000 all | 1.0 | 17.00 all | 1.0 |
| `matrix_spectrum` | grid | train / val / interp / wild | 0.050 / 0.000 / 0.000 / 0.000 | 1.000 all | 1.0 | 16.95 / 17.00 / 17.00 / 17.00 | 1.0 |
| `poly_vector_value` | state-MLP (seed 1) | train / val / interp / wild | 0.975 / 1.000 / 0.958 / 0.375 | 1.000 all | 1.0 | 16.02 / 16.00 / 16.04 / 16.62 | 1.04–1.17 |
| `matrix_spectrum` | state-MLP (seed 1) | train / val / interp / wild | 1.000 / 1.000 / 1.000 / 0.900 | 1.000 all | 1.0 | 16.00 / 16.00 / 16.00 / 16.10 | 1.0 |
| `poly_vector_value` | transformer (seed 1) | train / val / interp / wild | 1.000 all | 1.000 all | 0.0 | 16.00 all | 1.06–1.10 |
| `matrix_spectrum` | transformer (seed 1) | train / val / interp / wild | 1.000 all | 1.000 all | 0.0 | 16.00 all | 1.0 |

Read honestly:

- The grid proposer mirrors 2MC4 P0: round 0 is 0.000 everywhere on G3 and
  on 3 of 4 G4 splits, and the declared symbolic repair reaches 1.000 in one
  round (17 calls = 16 proposals + 1 revision). G4 train round 0 is 0.050:
  one grid matrix happens to match one task's trace/determinant.
- With the state-MLP proposer (policy5 seed 1), round 0 equals pure policy
  acceptance (G3 wild 0.375, G4 wild 0.900) and the loop rescues every
  rejected prompt to 1.000 in one repair round. With the transformer
  proposer (seed 1), round 0 is already 1.000 everywhere, so no revision is
  needed. The repair operator is declared symbolic and uses exact
  residuals; the neural contribution is round 0, the loop contribution is
  final acceptance. 2M8 bridge integration / live replay is not started.

## Model kinds and sizes (plan, <= 2M per model)

| model | size | job | status |
|---|---|---|---|
| state-MLP policy | 0.01–0.1M (9k–11k now) | cheap baseline over the prefix derivation state | measured on G3/G4 (N2) |
| program transformer | 0.3–1.0M (4–6 layers, d=128–192, 4–8 heads, context 64–128 tokens) | sequence policy over the same token language | measured: 0.54M, G3/G4 wild 1.000 (N3) |
| candidate ranker | 0.05–0.2M | rank top-k of on-policy proposals, trained on policy outputs (not sparse grid) | later (open) |
| residual/world model | <= 0.1M | proposal prior only, never an acceptor | later (open) |
| library learner | no neural net | MDL anti-unification over shared typed programs; abstractions become single tokens | measured: G1 -> G3 37.5% held-out DL gain (N4) |

Training recipe for all policies: expert seeds (checker-verified), then
behaviour cloning, then expert iteration (STaR), 3–5 seeds; optional
exact-reward GRPO only after the policy is strong; report pure neural
acceptance vs acceptance after declared symbolic repair separately.

## Gates for 2MC5

- Wild exact acceptance >= 0.90 pure neural, no injected root parameters
  (declared tool-assisted programs reported separately): **met on the new
  grammars by N3** (transformer 1.000 wild, 3 seeds, G3 and G4; no numeric
  prompt features; leaves bound by the interpreter). N2 state-MLP is 0.400
  (G3) and 0.917 (G4) on strict wild. Note: the transformer's only prompt
  input is the grammar/distinct token; prompt values never enter the
  network, so its 1.000 measures a structure-token policy and is a
  representation ablation against N2's signed-log features, not a
  like-for-like capability gain.
- Zero false accepts; fail closed on unsupported prompts; content-shuffle
  collapse check for any feature-based model: checker-only acceptance in
  every run; gate checks fail-closed prompts and 0 oracle disagreements in
  round-trip runs. The shuffle-collapse check was not run (the transformer
  takes no numeric prompt features).
- Library transfer on a second grammar: **met** (G1 -> G3 held-out DL
  -37.5%, A0 96 + A1 32 uses; G1 -> G4 explicit negative result 0.0%).
- 3-seed variance reported; do not call 0.863 vs 0.877 a gain: reported for
  N2, N3 and N4.
- At least 2 distinct accepted witnesses on >= 50% of wild prompts: **met
  in 4 of 6 runs** with the two-seed transformer (G3 0.85/0.25/1.00; G4
  1.00/1.00/0.45); single-expert runs do not meet it consistently.

## Milestones

- **N0** error analysis of 2MC3 wild misses (done: all misses are
  magnitude-extrapolation wrong-residual programs; 27/33 never solved).
- **N1** shared exact language + 4 exact checkers + task audit (done:
  821 tasks, 722 expert programs, gate in `make check-2mc` and
  `make check` (76 checks at N1; 113 after N3–N5); G3/G4 strictly split,
  parsers reject negations).
- **N2** state-MLP baseline on the new grammars (done: 10,575 and 9,291
  params, 3 seeds; strict wild 0.400 and 0.917, uniform 0.025–0.075 /
  0.000; earlier 0.980/1.000 was split overlap and is withdrawn).
- **N3** small program transformer (done: 539k/542k params, same budget
  as N2, wild 1.000 both grammars all 3 seeds; uniform 0.000–0.050).
- **N4** library learning across grammars and diversity (done: G1 -> G3
  37.5% held-out DL gain with A0/A1; G1 -> G4 negative; two-seed diversity
  4/6 runs meet >= 2 witnesses on >= 50% wild). Novelty term and top-k
  ranker remain open.
- **N5** checker-in-the-loop round trip on 2MC5 grammars (done: grid round
  0 0.000 -> final 1.000 in 1 round; state-MLP round 0 0.375/0.900 wild ->
  final 1.000; transformer round 0 1.000; 0 false accepts/rejects). 2M8
  bridge integration and live replay are not started (blocked by the 2MC4
  P3 live-replay dependency on Ollama).

## Layout

```
generation_2/2MC/2MC5/
  README.md                    # this plan + results
  scripts/
    lang5.py                   # shared exact language + 4 checkers + tasks
    policy5.py                 # N2 state-MLP baseline for G3/G4
    transformer5.py            # N3 program transformer (+ N4 --two-seeds)
    analyze_policy_misses.py   # N0 error analysis of the 2MC3 wild policy
    library_transfer5.py       # N4 MDL library transfer across grammars
    roundtrip5.py              # N5 checker-in-the-loop propose/verify/revise
  corpus_5/                    # gitignored: miss_analysis.json, policy5_*.json/.npz,
                               #   transformer5_*.json/.pt, library_transfer5.json,
                               #   roundtrip5_*.json
tools/audit/test_2mc5_contract.py   # gate (113 checks) in make check-2mc and make check
```

Related changes: `2MC3/scripts/program_policy.py` gained
`--save-ckpt` / `--load-ckpt` so the N0 analysis evaluates the recorded
library policy; `make check-2mc` and `make check` now run the 2MC5 gate
as well; the 2MC3 README split description was corrected to match
`wild_common.py` (parameter groups are shared across some splits by
design).
