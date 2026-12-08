# The Mathematics of Lancius

A complete map of the load-bearing mathematics in this system, from
the arithmetic substrate to the evidence gates to creation — with
the exact constants, the measured numbers, and where each piece is
proven or merely claimed. Written 2026-12-06 from the tree itself
(`src/`, `tools/prm/`, `generation_2/2M/`, `generation_2/2MC/`).

Companion documents: `docs/HOW_IT_WORKS.md` (mechanics),
`docs/TRAINING_FRAMEWORK.md` (training layer),
`KNOWN_LIMITATIONS.md` (boundaries), `docs/DESPOT_TRUTH_V2.md`
(per-kernel proofs).

---

## 1. Arithmetic substrate: exactness below everything

Two number systems coexist, deliberately:

- **Exact rationals** for verification semantics. Algorithm steps
  (`tools/prm/algos.py`, ~190 algorithms) carry `Fraction` values;
  defect injection and label realizability are rational computations.
  Overflow is not a concern at these magnitudes, and equality is
  decidable — the foundation of the sound final-answer contract.
- **Checked machine arithmetic** for shapes/sizes
  (`src/core/lancius_checked.c`, only 46 lines): add/mul with
  overflow pre-checks (`a > SIZE_MAX - b`), shape products, byte
  counts. Every size computation in the runtime goes through these;
  a wrap is an error return, never a small allocation.

Floating point discipline (each item a measured scar):

- **Softmax/CE**: max-subtraction before exp; all-`-inf` rows are
  `NUMERICAL`, not silent zeros (all-masked attention rows are the
  one documented exception: zeros for causal safety).
- **LayerNorm**: biased variance ($1/n$, matching torch to 6.7e-16),
  $\varepsilon = 10^{-5}$ pinned (`LANCIUS_NORM_EPS`), not per-node tunable.
- **GELU**: tanh approximation (GPT-2/BERT form), measured max
  deviation $4.74\times10^{-4}$ from erf-exact. It is the *defined*
  semantics, verified against its own closed form — not an accident.
- **INT8 accumulation in int64**: int32 overflows past 132,104 terms
  at full scale; the widening is a correctness requirement, not tuning.
- **Scaled sum-of-squares** (LAPACK-style `lassq`) in clipping/MSE so
  norms near `DBL_MAX` don't overflow intermediate squares.
- **Quantization**: per-tensor and per-channel scales
  $\text{scale} = \max|x|/127$; INT8 clamp $[-128,127]$ is inert
  because the scale construction makes $-128$ unreachable.

## 2. Graph calculus: scheduling and memory as static analysis

The IR is a static SSA DAG (72 opcodes, rank ≤ 4, shapes frozen in
serialized models). Execution is planned, not interpreted:

- **Waves**: nodes whose inputs are ready form execution waves
  (topological levels); parallel execution is wave-parallel with
  per-row independence giving bit-identical results.
- **Memory planning** (`lancius_memory_planner.c`): liveness
  intervals `[birth_wave, death_wave)` per node → first-fit free-list
  allocation over a bump arena with a 32-byte SIMD alignment contract.
  Terminal sink nodes are pinned (a backward-pass overwrite bug class
  that cost a real incident class, P0).
- **Graph optimizer**: currently a single fusion pattern (conv+relu
  → fused op, guarded by consumer count = 1 and shape equality).
  Everything else is conservatively unfolded. This is the thinnest
  layer in the stack — see research problem R7.
- **Bytecode VM**: a second, 2-D-only executor over a 7-op subset,
  kept semantically parallel to the scheduler by construction tests.
  A deliberate duplicate-semantics surface.

## 3. Differentiation: the clone-transform VJP

Autodiff (`src/math/lancius_autodiff.c`) transforms the forward graph
into a training graph by cloning and attaching adjoint builders per
op. Its theorems, all finite-difference proven:

- **Broadcast adjoints** reduce over broadcast axes (trailing-rank
  alignment); ill-shaped gradients fail loud, never train as zero.
- **Embedding adjoint** is scatter-add (the only sparse-gradient op).
- **Norm backwards** are exact incl. gamma/beta gradients (~1e-9..1e-11).
- **Fail-loud completeness**: if any VJP can't be written, autodiff
  returns NULL for the whole graph (a partial graph that silently
  trains as zero is the one unforgivable outcome). Coverage as of
  the training-framework landing: all ops except KV-cache read/write
  differentiate (attention/GQA/SwiGLU/RoPE backwards were completed
  then; gradient-checked in `audit_train_framework`).
- **No tape, no higher order**: the training graph is built once and
  replayed (persistent graphs in every trainer). Second derivatives
  and `vmap` do not exist — a stated boundary, not an oversight.

## 4. Optimization dynamics

The stateless lib (`lancius_train.h`, oracle-verified against torch):

- SGD: $w \mathrel{-}= \eta g$
- SGDM (PyTorch convention, no $(1-m)$ factor — effective step
  amplified by $\sim 1/(1-\mu)$): $m \leftarrow \mu m + g$; $w \mathrel{-}= \eta m$
- AdamW (Loshchilov–Hutter decoupled decay): $w \leftarrow (1-\eta\lambda)w - \eta \hat m/(\sqrt{\hat v}+\epsilon)$, agreeing with `torch.optim.AdamW` to 5.6e-16 over 20 steps.
- **Global-norm clipping** with scaled-sum-of-squares norms (more
  accurate than torch's $+10^{-6}$ denominator fudge — a characterized,
  documented divergence).
- **Schedules**: cosine and warmup-cosine in the lib; the framework
  adds linear/exponential/multistep/one-cycle (see
  `docs/TRAINING_FRAMEWORK.md`).

The cautionary tale encoded in `KNOWN_LIMITATIONS.md`: the legacy
MSE-on-logits trainers applied the batch factor $2/pe$ **twice**,
making steps scale as $1/R^2$ — at batch 1024 the shipped step was
$2.1\times10^{-8}$, pinning the model at chance (0.3306) where the
fixed form reached 0.5155. Related theorem: MSE-on-logits and CE
gradients differ by the input-dependent softmax Jacobian — *no
constant learning-rate rescales one into the other*, and MSE-on-logits
caps achievable CE at $\ln(1+(C{-}1)/e)$.

Batch-invariance is now a stated invariant (callers divide by 256;
LR/clip units are per-mean-row), and checkpoint selection is
lexicographic (worst-split normalized MAE, then MSE) — multi-objective
selection by explicit ordering rather than a scalarized sum of
incommensurables. Plateau early stopping (relative-delta patience)
is the house stopping rule; creation models plateau at epochs 6–17.

## 5. Learning objectives for verdicts: the ordinal construction

The judge is a 5-class softmax over verdict levels
$\{-1, -\tfrac12, 0, +\tfrac12, +1\}$, trained with cross-entropy
plus **ordinal label smear 0.2** (soft targets concentrated on the
true level with neighbor leakage — encoding that levels are ordered,
so confusing adjacent levels is cheaper than distant ones). The
reported verdict is the posterior expected level,
$\sum_i p_i \ell_i$, clipped to $(-1+10^{-6},\,1-10^{-6})$;
$-2$ is reserved as a non-logic fault sentinel, never a truth value.

**Calibration** is one parameter: a logit scale fitted post-hoc,
stored as checkpoint *metadata* and applied at export only
(checkpoints always hold uncalibrated weights — calibration is a
serving transform, not training state). Audited consequence worth
remembering: corpus MAE $\sim 5\times10^{-7}$ is a softmax clamp
artifact, and 1.0000 accuracy is *label-rule reproduction* on
generated checker features, not open-ended proof ability. The
system's honesty about this is itself a designed property.

## 6. Exact symbolic semantics (the moat)

- **Step derivations as exact rational sequences.** Each algorithm
  defines canonical steps with exact values; a candidate is executed
  against the reference, never pattern-matched.
- **Defect injection with realizability proofs.**
  `level_realized()` (`tools/prm/verifier5.py`) decides, per level,
  whether a candidate *actually realizes* the requested verdict
  (all-exact for +1; final-exact + a working-step defect for +0.5;
  omission-with-all-present-exact for 0; etc.). The generator
  *refuses* unrealized labels — this removed a label-noise floor
  (577 train / 145 test rows) in the I6 cycle and is why feature 57
  is `n_wrong`, not mean-relative-error: one wrong step must read
  the same at every chain length.
- **The answer-only contract**: only the claimed final answer counts.
  `build_synthetic_rep` maps claimed ∈ acceptable → all-exact rep;
  claimed ∉ acceptable → final-slot-wrong rep (with the corner case
  claimed == last-step-value handled by perturbation); no claim or
  unverifiable → all-missing rep. Intermediate values are
  inadmissible evidence by construction.
- **Acceptable-final sets** are per-algorithm algebra: quadratic
  roots {x₊, x₋}, slope-vs-intercept narrowed by problem text,
  poly-vector common-root intersection. Empty intersection → the
  undecidable row (fail closed), never a guess.
- **Structure assertion**: params are re-derived from the problem
  text by deterministic parsers (Python reference + bit-exact C
  mirror in `feature_full.c`, 136-case equivalence battery);
  `struct_ok` gates coord 50. Unparseable → fail closed with the
  undecidable pattern, never a fabricated random instance (a bug
  class that once verified users against *somebody else's problem*).

## 7. Evidence and decision theory (the AFDE layer)

Where the system's original mathematics lives:

- **Wald SPRT**: boundaries $A = \ln\frac{1-\beta}{\alpha} \approx 4.50$,
  $B = \ln\frac{\beta}{1-\alpha} \approx -2.29$ for α=0.01, β=0.10.
  Clone verdicts become log-likelihood ratios; aliased clones count
  **once** (n_eff = 1 — they are one observation, however many files
  symlink them; genuinely distinct clones combine as
  mean-logit × √n_eff).
- **Log-opinion pooling** for distinct clones (geometric mean of
  odds); identical verdicts keep the bridge median exactly.
- **HARQ ledger**: FDE iterations soft-accumulate discounted LLR
  (factor 0.5) instead of best-replaces-best — evidence persists
  across revisions with correlation discounting.
- **Value of information**: in the undecided zone, revise iff
  $P(\text{wrong})\cdot C_{ERR} > C_{REV}$ (1000 vs 50 in the current
  calibration — explicitly arbitrary units, now documented as policy).
- **Conformal thresholds**: split-conformal style per-family
  thresholds with empirical false-accept ≤ α on calibration rows
  (`calibrate_conformal_2m5.py`). Measured honesty note: thresholds
  land at +0.5+ε because verdicts saturate at discrete levels, so
  the conformal guarantee is nearly vacuous on saturated outputs —
  it bites exactly when verdicts stop saturating.
- **Cycle/stall detection** as a Lyapunov-style non-progress
  certificate: repeated (candidate, family) or two sub-10⁻³
  improvements stop the loop.
- **Posterior upgrade (2M-cycle)**: with per-clone class
  probabilities exposed, evidence is the exact-class log-odds
  $\log\frac{p_4}{1-p_4}$ at unit weight — the multinomial accept
  coordinate — replacing the legacy calibration constant 0.35 on
  scalar verdicts. Scalar path retained for compatibility.

## 8. Representation geometry

- **Sparse predicate schema**: 8 informative coordinates of 65
  (50 struct-ok, 53 final-exact, 55 undecidable, 57 any-wrong,
  58 family-id, 59 overall-row, 60 final-step-row, 61 local-valid),
  z-scored with pinned corpus mu/sd and clamped at ±8. The other
  57 coordinates are raw-zero — post-normalization constants. This
  rank deficiency is simultaneously the schema's strength (label
  rules are literally readable off the coordinates) and its ceiling
  (no content information; see §10).
- **Graph3d coordinates**: encode quantizes feature subsets into
  $(x, y, z)$ with $y$ = family id (a historical alphabetical-order
  bug here once routed 6 of 8 families wrong). Decode reconstructs
  feature vectors by level regions.
- **Traversal** (`graph3d_traverse`): (1) z-scan at the start point;
  (2) multigrid descent — x strides {16, 8, 4, 2, 1} coarse-to-fine;
  (3) expander hash jumps — 8 deterministic splitmix64 long-range
  edges; (4) heat-kernel-style short random walks (3×6 steps sampled
  at endpoints). Deterministic throughout; early exit at verdict +1.
  Measured: 4–6 disconnected solution basins per family at the sound
  threshold (0-dim persistence, §9) — the traversal's phases exist
  because the verdict field is multi-basin, not a single hill.
- **Spectral axis**: Laplacian eigenmaps (first non-trivial
  eigenvectors of a kNN graph Laplacian) regressed onto features
  (Nyström extension) give a geometry-aware x-coordinate. Measured
  label purity 0.66–1.00 vs predicate-bit buckets 0.91–0.96 — *below*
  the bits. Retained for traversal geometry, opt-in since the 2MC
  cycle; Euclidean-vs-Poincaré distortion is indistinguishable at
  this scale (a negative result, recorded).

## 9. Topology diagnostics

- **0-dimensional persistence**: union-find sweep of superlevel sets
  {verdict ≥ t} over a kNN graph of held-out rows = the merge tree
  of the verdict field. Found 4–6 persistent basins per family —
  real coverage structure, and the reason traversal needs phase 1
  (z-scan) and phase 3 (hash jumps) at all.
- **Sheaf coherence**: local incompatibility $\overline{|v_i - v_j|}$
  over kNN neighbours as a gluing-obstruction measure. Measured
  **vacuous at saturated fluid verdicts** (zero variance — the
  signal only exists at logit level ). Recorded as a
  diagnostic dead end until judge logits are exposed to it.

## 10. Creation mathematics

- **Inpainting as conditional expectation.** Masked-predicate MSE
  training fits $E[x_{53},x_{57},x_{61}\mid\text{context}]$ under a
  Gaussian model. With sparse context (5 effective bits), the model
  is a prior machine: masked MSE 0.09–0.17, oracle agreement
  0.80–0.92, balanced accuracy 0.907 — mostly reading coords 50/55.
  The MSE-separation inversion (correct rows recreate *worse*,
  0.16–0.18 vs 0.05–0.10) is a theorem about hard targets vs soft
  outputs, not a bug: **MSE must never rank candidates; the created
  label may.** False-valid rates 1.3–17% per family disqualify
  creation as an acceptor — the standing contract.
- **Content conditioning** (2MC program): targets stay predicates,
  context gains params/claim/steps in the spare coordinates. The
  falsifiable gate is permutation collapse — if shuffling content
  doesn't destroy accuracy, the model isn't using it.
- **Construction checking as algebra**: factored-form polynomials
  expand to coefficients; evaluation at prescribed points is a ring
  homomorphism the checker computes exactly. Creation acceptance
  becomes decidable over a grammar — the deterministic counterpart
  of the learned proposer.
- **Induction learning**: the tiny LM (2-layer transformer, decomposed
  SDPA) reaches 1.0000 next-token accuracy on held-out repeat-triples
  — in-context copy is learnable by Lancius-native training at
  25,920 parameters, loss ~1.05 (positional floor from unpredictable
  early tokens included).

## 11. Information limits (measured, not conjectured)

- **PRM 16-feature featurizer**: byte-count features give
  *bit-identical* vectors for mathematically different steps
  ("3+4=7" vs "3+4=8") — accuracy on such minimal pairs is forced
  to ~50% by construction. A proof, recorded in
  `tools/prm/bench_complexity.py`.
- **Sparse-schema ceiling**: judge accuracy 1.0000 is reproduction
  of the label rule on generated features (MAE ~5e-7 is a clamp
  artifact). All generalization claims are bounded by the corpus
  generator's defect algebra (§6) — synthetic labels, injected
  defects, no human derivations.
- **Clone aliasing**: 8 clones/ family are symlinks to one payload;
  ensembles are single observations wearing eight hats. Every
  evidence formula in §7 is shaped by this fact.

## 12. Frontier invention program

Numbered research problems, each with its falsification experiment.
These are the lab's candidate contributions beyond commodity
training machinery:

- **R1 — Verify-while-generating evidence processes.** Generalize
  AFDE: sequential hypothesis testing priced per token/step, where
  creation proposals are hypotheses and the exact checker is the
  oracle. *Falsified if* per-step evidence pricing doesn't beat
  whole-answer gating on revision efficiency at fixed false-accept.
- **R2 — Certificate-carrying features.** Feed exact checker
  derivations (proof objects) as model inputs alongside predicates.
  *Falsified if* content-permutation controls don't collapse.
- **R3 — Clone-correlation evidence theory.** Beta-binomial /
  effective-sample-size calculus for aliased ensembles, replacing
  √n_eff heuristics. *Falsified if* fitted correlation doesn't
  predict gate calibration error better than n_eff=1.
- **R4 — Persistence-guided traversal.** Use merge-tree basins
  (not heuristic phases) to route search; basin prototypes instead
  of full grids. *Falsified if* steps-to-+1 doesn't beat multigrid.
- **R5 — Sheaf coherence at logit level.** Expose judge logits;
  measure gluing obstruction where it can actually vary. *Falsified
  if* incoherence doesn't predict judge error on held-out rows.
- **R6 — Construction algebra.** Commutative-diagram view of
  create-then-check: neural proposer over exact grammar homomorphisms,
  widened grammar by grammar. *Falsified if* false-valid on held-out
  constructions exceeds 2% after ranking by created label.
- **R7 — Compiler-level fusion.** Elementwise/linear fusion in the
  scheduler (the optimizer pass today fuses exactly one pattern).
  *Falsified if* fused kernels don't beat pass-per-op by ≥2× on MLP
  shapes at equal oracle error.
- **R8 — Deterministic reduction algebra.** Fixed-order tree
  reductions making training bit-reproducible under any thread
  schedule (conv_bwd_w is the known nondeterministic site).
  *Falsified if* reproducibility costs >10% throughput.
- **R9 — Beyond-temperature calibration.** Isotonic/conformal joint
  calibration replacing the single logit-scale trailer.
  *Falsified if* expected calibration error doesn't improve on
  held-out families.
- **R10 — Fisher-geodesic / Ricci routing on the verdict field.**
  Needs exposed judge distributions + irregular graph; listed in
  2M5's "not yet" and still open. *Falsified if* geodesic traversal
  doesn't beat heat-kernel walks in samples-to-+1.
- **R11 — Tensor-network ensemble contraction.** Needs genuinely
  independent clones; contraction over clone posteriors as a
  structured ensemble exact alternative to log-opinion pooling.
- **R12 — Hyperbolic coordinates.** Measured indistinguishable at
  current scale (negative result); revisit only if coordinate
  dimension grows by an order of magnitude.

## Appendix A: constants worth remembering

| Constant | Value | Meaning |
|---|---|---|
| α / β (SPRT) | 0.01 / 0.10 | false-accept / false-reject targets |
| A / B (Wald) | ≈ +4.50 / ≈ −2.29 | LLR acceptance/rejection boundaries |
| COST_ERR / COST_REV | 1000 / 50 | VoI revision economics (policy, arbitrary units) |
| HARQ discount | 0.5 | per-iteration LLR decay |
| LLR_WEIGHT (legacy) | 0.35 | scalar-path evidence calibration (superseded by posterior path) |
| Conformal α | 0.01 | per-family false-accept bound |
| Ordinal smear | 0.2 | soft-label leakage to neighbouring levels |
| Norm clamp | ±8 | z-score clamp after pinned normalization |
| Norm ε | 1e-5 | LayerNorm/RMSNorm epsilon (pinned, torch-matching) |
| GELU deviation | ≤4.74e-4 | tanh-approx vs erf-exact (measured) |

## Appendix B: measured numbers worth remembering

- Creation: masked MSE 0.080–0.136/family, oracle agreement
  0.80–0.92, balanced-acc 0.907, label-1 never recreated,
  masked-input invariance exact 0.0 (n=3,388).
- Spectral purity 0.66–1.00 vs predicate bits 0.91–0.96.
- Persistence: 4–6 solution basins/family at sound threshold.
- Judge corpus MAE ~5e-7 = clamp artifact; acc 1.0000 = label-rule
  reproduction. Unified-training judge MAE 0.09–0.34 vs production
  ~1e-6 (why the unified model was not promoted).
- Traversal: ~0.31 s in-process guided revision end-to-end.
- Feature extraction: C path bit-exact, ~3.5×; corpus eval 8.7×.

## Appendix C: file map (where each piece of maths lives)

| Mathematics | Primary files |
|---|---|
| Checked arithmetic | `src/core/lancius_checked.c` |
| Graph/scheduling/memory | `src/ir/`, `src/runtime/lancius_scheduler.c`, `lancius_memory_planner.c` |
| Differentiation | `src/math/lancius_autodiff.c`, `lancius_kernels.c` |
| Optimization | `src/train/lancius_train.c`, `lancius_framework.c` |
| Exact semantics | `tools/prm/algos.py`, `verifier5.py`, `generation_2/2M/2M1/feature_extractor.py` + `feature_full.c` |
| Evidence/gates | `generation_2/2M/2M5/solve.py`, `scripts/calibrate_conformal_2m5.py` |
| Geometry/traversal | `generation_2/2M/2M6/plugin/graph3d.c`, `generation_2/2M/2M5/spectral/` |
| Topology diagnostics | `tools/audit/persistence_2m5.py`, `sheaf_coherence_2m5.py` |
| Creation | `examples/train_create.c`, `generation_2/2MC/` (track plan) |
| Proof discipline | `docs/DESPOT_TRUTH_V2.md`, `make check*` gates |

## Appendix D: frontier program implementation status (2026-12-07)

- **R1 verify-while-generating**: LANDED (partial) — sequential SPRT
  ledger over claimed values in 2M8's generative FDE (first-occurrence
  and saturated fast paths preserved; borderline repeats must cross
  the Wald boundary A≈4.50).
- **R2 certificate-carrying features**: LANDED (first positive
  result) — content corpus v1 + predicate-only creation in 2MC1.
  Rows carry parameters, candidate claim, canonical steps and
  residual evals on the spare coords; the creation model
  (65→4096→7168→3, 29.66M, `--mask-inputs "53,57,61"`) predicts only
  the three derivation predicates. On the algorithm-held-out test it
  agrees with the exact oracle at 0.989 (bacc 0.993, false-valid
  1.5%). Label-1 producibility — the sparse model's recorded failure
  (0/13,287) — is recovered: 936 created, 0.935 recall. Content
  permutation collapses bacc 0.993 → 0.816, below the 0.849
  content-free prior, so the falsification criterion (controls don't
  collapse) is not met; the literal ≤0.65 gate is unreachable on
  this schema because unmasked sparse coords alone give 0.849.
  Exported graph matches the checkpoint at 5.9e-15 and ignores the
  raw masked coords exactly (mask folded into the weights). Creation
  remains advisory; the exact checker still decides.
- **R3 clone-correlation evidence**: LANDED (estimator form) —
  latent-logit intraclass ρ̂ with n_eff = n/(1+(n−1)ρ̂) on the
  posterior path; aliased clones remain one observation.
- **R4 persistence-guided traversal**: DEFERRED — in-process callback
  landed (0.31 s guided revision); basin-prototype routing not yet
  wired (marginal while traversal is cheap).
- **R5 sheaf at logit level**: MEASURED NEGATIVE at posterior level —
  Fisher incoherence is also ≈0 (posteriors saturate one-hot);
  needs pre-softmax logits to bite. Audit upgraded and recorded.
- **R6 construction algebra**: LANDED for polynomial vectors —
  `poly_vector_create` checker (factored/expanded parsing, exact
  evaluation steps, distinctness) in Python + C, bit-exact;
  live-accepted valid constructions, rejects `<t-5, 1>` class.
- **R7 compiler fusion**: LANDED (pattern-level) — LINEAR_TANH/
  LINEAR_GELU fused ops + graph-optimizer pattern, decomposition
  VJPs, wired into trainers/exports; fused≡unfused to 1.4e-16.
- **R8 deterministic reductions**: LANDED for conv backwards —
  output-parallel form, bit-identical across thread counts
  (verified OMP_NUM_THREADS=1 vs 8).
- **R9 beyond-temperature calibration**: MEASURED NEGATIVE at
  current saturation — split-half isotonic vs raw conformal are
  identical (FPR 0 / TPR 1) on calibration distribution; revisit
  when verdicts stop saturating.
- **R10 Fisher-geodesic routing**: PLUMBING LANDED — per-clone
  posteriors exposed in 2M5/2M6/2M8 bridges + `fisher_rao_distance`;
  geodesic traversal itself not yet wired (saturation makes it
  equivalent to scalar verdict ordering today).
- **R11 tensor-network ensembles**: DEFERRED — needs genuinely
  independent clones (current trees are aliases by construction).
- **R12 hyperbolic coordinates**: DEFERRED — measured
  indistinguishable from Euclidean at current scale (negative
  result stands).
