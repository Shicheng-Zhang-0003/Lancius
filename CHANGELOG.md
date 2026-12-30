# Lancius Changelog

## Unreleased - 2026-12-23 (post-RC1 truth and 2MC contract fixes)

**Math and code**
- New stable ops `LOG_SOFTMAX` (79, persistable, differentiable) and
  `LOG_SOFTMAX_BWD` (80): max-subtracted log-softmax over the last axis and
  its VJP `grad - exp(logp) * sum_last(grad)`; wired through the op table,
  registry static asserts, shape inference, scheduler (handled before the
  vision-op router because 79 >= CONV2D), autodiff VJP, v2 serialization,
  and `audit_creation_ops` (op-registry flags + extreme-logit KL check; the
  forward kernel is cross-checked by the KL-row NumPy oracle and the
  backward by the GRPO finite-difference check).
- `lancius_kl_rows` rebuilt from `LANCIUS_OP_LOG_SOFTMAX`: no `0 * -inf`
  masking, finite for logit gaps of 2000 (row KL = 2000), now covered by an
  independent NumPy oracle.
- INT8 quantizer uses `rint` (round-half-to-even under the default rounding
  mode) instead of `round` (half-away-from-zero) in both per-tensor and
  per-channel paths; clamp remains [-128,127] (documented divergence). The
  H5 oracle now pins ties-to-even.
- `tools/audit/trainlib_dump.c` + `trainlib_oracle.py`: independent NumPy
  references for `lancius_kl_rows`, `lancius_advantage_ce`,
  `lancius_grpo_loss`, `lancius_ppo_loss`, `lancius_dpo_loss`, `lancius_gae`
  and `lancius_ppo_value_loss` (+16 checks; oracle 290 -> 306).

**2MC creation contract**
- `poly_vector_create` checker now requires both component polynomials to
  be **nonzero** and, for `distinct = 1`, **not scalar multiples** of each
  other (projective distinctness). Implemented in Python
  (`feature_extractor.py`: steps eval0, eval1, nonzero0, nonzero1, distinct;
  Step 7b rep) and C (`feature_full.c` `A_POLYCREATE`, rebuilt .so). Prompts
  in `polyvec_common.py` and `wild_common.py` state "nonzero" and "not
  scalar multiples"; parser keywords "scalar multiple"/"proportional" added
  on both paths, with the C `final_exact`/`any_wrong` features aligned to
  Python for zero-component candidates (last slot = `nonzero1` for d=0;
  "not proportional" for d=1, where zero is proportional only to zero).
  Parity 33/33 including zero-component, zero-zero and scalar-multiple
  candidates; live stress 35/35 pipeline (factor) and 23/35 (raw).
- 2MC3: root candidates skip proportional pairs; world-repair proposals
  exclude (0,0); value corpus regenerated on the 2048-candidate eval pool
  (the old 256-candidate corpus has zero train positives under the corrected
  contract); M1/M2/M3/M6/M7/M8 numbers recomputed and README updated. Fixed
  `program_policy.policy_grad` inverted sign (advantage/entropy/KL
  finite-difference checked), `ref.forward` unpacking, dense-reward distinct
  check to projective comparison, and the base-grammar `t0 = 0` distinct
  seed (`p0 + t^2`, not the scalar multiple `p0 + t`). Conformal K is
  calibrated on val only and applied unchanged to every split.
- 2MC4: `creation_roundtrip.py` removes the dead `c0` line, drops the false
  "clamped" docstring, measures false accepts AND false rejects against an
  independent direct oracle, and repairs zero/proportional drafts with
  root-preserving symbolic moves; round0 = 0.000, final = 1.000 on all
  splits with 0 oracle disagreements. README updated.
- 2MC2 `EVAL_CONTRACT.md` balanced-acc row now states the binary
  class-4-vs-rest definition the code computes; `eval_polyvec_rational.py
  --mode` picks the matching default checkpoint/corpus and rejects a
  mismatched corpus mode.

**Exact-structure training primitives (central framework, 2026-12-23)**
- New framework module `include/lancius/lancius_exact.h` +
  `src/train/lancius_exact.c` (added to the makefile library; CMake globs
  `src/train/*.c`). Seven additive primitives on exact rationals with
  128-bit intermediates and fail-loud overflow: generator-first
  sampling/verification/diversity, idempotent exact projection layers with
  residual badness, basis/support menu with exact linear solve,
  exact-predicate decision-tree gates (integer Gini), orbit canonical
  form/section/conjugator, exact residual games with dense reward =
  penalty drop + greedy expert, and unique normal forms with injective
  Cantor rank/unrank.
- `examples/audit_exact_train.c`: 193-check contract gate wired into
  `make check` (and `SAN_AUDITS`); covers rational overflow, NULL/error
  contracts, exact generators incl. large heights and zero D, projection
  idempotence, structural support masks, gate trees on huge coefficients,
  conjugators, game reward telescoping, rank/unrank bijection and encode
  overflow, framework integration. Sanitizer gate: 43/43 audits clean.
- `examples/train_exact6.c`: framework trainer (modules + AdamW + graph
  autodiff + exact layers) wired into `make check`. Measured: 3-layer
  projection stack valid 96/96 train + 64/64 wild, pre-projection badness
  1.97 -> exact 0, P(P(x))=P(x) over 200 random drafts; exact gate tree
  64/64 train, 32/32 wild huge (float MLP baseline 0.922 / 0.500); support
  selector 8/8 regimes, 40/40 random/huge solves; 3/3 quad and 5/5 matrix
  generators; orbit 24/24 canon+conjugator; residual policies G3 29/29,
  G4 48/48 wild rollouts (mean 1.03 / 1.00 steps); normal form 66/66
  pairs. Exactness is bounded by int64 storage: out-of-range results
  report OVERFLOW (no wrap).

**2MC6 expanded training pass (2026-12-26)**
- Task families doubled to 2256 strict-split tasks: `quad_root_case`
  (480/160/240/160), `hermite_support` (192/64/64/128), `matrix_orbit`
  (192/64/64/128), `gen_form` (128/48/48/96); nonzero `D` draws exclude zero
  in every split (`gen_form` classes balanced 64/64 train), wider train pools
  for `gen_form` T and `matrix_orbit` values; 2MC5 821 tasks unchanged.
- Residual-game registry expanded to 16 G3 + 12 G4 train specs and 10 G3 +
  12 G4 wild specs (full specs disjoint; 90 G3 / 120 G4 wild rollouts).
- `train6.py` retrained from scratch for seeds 1–5 (`--seeds N`; ~2.5–4.2 s
  per seed, all pass thresholds): 4-layer projection stack (train 160, test
  128, MSE 13.15→0.00209 / 10.49→0.00156 / 10.62→0.00120 / 11.17→0.00095,
  raw valid 13/3/7/7 of 160 train and 0/1/2/0 of 128 wild -> 160/160 +
  128/128 every layer; idempotence 400/400; matrix 256/256; huge-invariant
  matrix 64/64); quad tree depth 3 exact all splits with 1040/1040
  certificates vs 516-param MLP 0.956/0.513/0.404/0.413 and wild per-class
  recall {0.975, 0.675, 0.0, 0.0}; all four leave-one-case-out trees have
  wild recall 0.0; support tree valid 1.0 with by-mask 112/112, 112/112,
  224/224 vs 226-param MLP wild 0.797; orbit tree exact with 448/448
  certificates and sections (mean 7.973 of 8 group witnesses) vs 708-param
  MLP wild 0.422; `gen_form` tree depth 1 valid 1.0 all splits vs 162-param
  MLP wild 0.50 (0.7708 seed 3; all-split by regime `D==0` 112/160 with
  wild 0/48, seed 3 wild 26/48; `D!=0` 160/160 with wild 48/48), sampler
  2560/2560 accepted (D==0 mean 7.769 unique of 8; D!=0 exactly 1 witness); generator library 144/144 quad, 240/240 matrix, D==0
  48/48; G3/G4 generator policy unchanged 640/640, 320/320; residual policy
  MLP (612/483 params, 1500 steps) train action accuracy 1.0/1.0, wild G4
  mean steps 1.00–1.05 vs random 1.73–1.77 on all 5 seeds, G3 tie 0.99–1.01
  vs 1.00–1.06, 0 false accepts/rejects, 0 telescoping; normal form 24-value
  grid 300/300 pairs, 9/9 encode, 500/500 canonical round-trip vs naive
  434/500 distinct seed 1 (443, 445, 449, 443 seeds 2–5).
- Gate `test_2mc6_contract.py` updated (174 checks on a clean tree, 172 with
  the ignored seed-1..5 files): new checks for huge-invariant matrix
  projection, by-mask support coverage, by-regime `gen_form` sampler,
  quad/orbit wild confusion coverage, 4 held-out root cases, residual
  rollout totals (90/120) and train action accuracy, and seeds 2–5
  threshold/determinism runs. 2MC6 README, 2MC roster row, STATUS,
  HOW_IT_WORKS (1476 clean-tree checks = 1201 + 113 + 162) and
  TRAINING_FRAMEWORK updated.

**2MC6 models over the exact primitives (2026-12-26)**
- New `generation_2/2MC/2MC6/`: Python mirror (`scripts/exact6.py`) of the
  seven `lancius_exact.h` contracts over unbounded `Fraction` (explicitly
  documenting the descending projective `(A,B,C)` vs ascending Hermite/G3
  `(c0,c1,c2)` conventions), plus four new procedural task families with
  strict group splits and huge-value wild: `quad_root_case` (240/80/120/80),
  `hermite_support` (96/32/32/64), `matrix_orbit` (96/32/32/64), `gen_form`
  (64/24/24/48); 1128 tasks, every label oracle-checked, no spec crosses
  splits.
- `scripts/train6.py` (numpy MLPs, seeds 1–3 pass all thresholds, seed 1
  deterministic except `wall_s`, ~0.8 s): quad predicate tree depth 3 exact
  1.0 on all splits with 520/520 certificates vs float MLP 0.925/0.500/
  0.392/0.438 (train/val/interp/wild); held-out root-case recall 0.0;
  support tree depth 1 valid 1.0 all splits vs MLP wild 0.797; generator-first
  library 72/72 quad (3/3 kinds) and 120/120 matrix (5/5 forms), `gen_form`
  tree 1.0 all splits vs two-class MLP (122 params) wild 0.8125 (0.50 on seeds
  2/3), G3/G4 wild generator policy 640/640 and 320/320 accepted at first try
  (mean unique 16.0 and 15.65; validity by construction, G3 target MSE wild
  1.2e5); 3-layer exact projection stack raw valid 0–4/96 train and 0/64 wild
  -> 96/96 + 64/64 every layer, pre-badness ~1.9, MSE 15.73/12.96/13.21 ->
  0.0050/0.0024/0.0026, idempotence 200/200 with residual check, matrix
  64/64; orbit tree depth 3 exact 1.0 all splits vs MLP wild 0.328,
  certificates 224/224, section 224/224, distinct-witness rate 0.75;
  residual-game specs moved into the exact6 registry with disjoint train/wild
  full specs; move policies use state-only features (no expert reward
  shown): G3 460 params, G4 363 params; G3 45/45 wild rollouts solved in 1.00
  mean steps vs random 0.98 (shallow game, no gain claimed); G4 60/60 solved
  in 1.12–1.35 steps vs random 1.67–1.78 across seeds (seed 1 1.13 vs 1.72);
  0 false accepts/rejects, 0 telescoping mismatches; normal form 136/136 grid
  pairs, 0 duplicate ranks, canonical rank round-trip 200/200 (by
  construction) vs naive raw coefficients 181/200 distinct canonical forms
  (seeds 2/3: 176, 171).
- `exact6.py` also mirrors `quad_section`/`quad_same_orbit`,
  `projection_check_idempotent` enforces the residual-0 clause, and the gate
  exercises a bad fixed point plus quadratic section/orbit equality.
- New gate `tools/audit/test_2mc6_contract.py` (153 checks on a clean tree,
  159 with all three ignored seed artifacts, 8 sections) wired
  into `make check-2mc` and `make check`; passes on a clean tree without the
  ignored `corpus_6/`, and when ignored artifacts exist checks seed-1 key
  metrics plus seed-2/3 threshold/determinism runs. 2MC6 README records
  methods, per-seed numbers and the honest caveats (generator by
  construction, held-out case impossible, shallow residual game, small
  untuned float baselines).

**2MC5 start (2026-12-23)**
- New `generation_2/2MC/2MC5/`: shared exact prefix expression language
  (exact `Fraction` semantics for `add sub mul pow2 div sqrt` plus the
  learned library macros `A0/A1`), task registry and four exact-checker
  grammars: `poly_vector_create` and `poly_vector_zero` (the real 2MC
  checkers) plus new `poly_vector_value` (create two nonzero polynomials
  with `p(t0)=u`, `q(t0)=v`, non-proportional when distinct) and
  `matrix_spectrum` (create a 2x2 rational matrix with given trace and
  determinant, nonzero off-diagonal entries). 821 tasks, all prompts
  re-parsed (0 failures), 722 declared expert programs accepted. G3/G4
  splits are strict (each parameter group in one split; wild = unseen
  templates on the held-out extrap group; each spec used once); G1/G2
  keep the 2MC3 template x parameter-group split (prompt-text disjoint,
  some parameter groups shared; the 2MC3 README split wording was
  corrected to match `wild_common.py`). G3/G4 parsers reject
  negative/contradictory prompts ("may be scalar multiples", "need not",
  "entry must be zero", "may be zero").
- N0 error analysis of the 2MC3 library policy (`analyze_policy_misses.py`,
  now possible via new `program_policy.py --save-ckpt/--load-ckpt`):
  wild solved 0.838 on a fresh sampling seed; sample categories accepted
  0.732, wrong_value 0.260, proportional 0.004, zero 0.004, invalid 0.0003;
  solved by group: zero 1.000, interp 1.000, extrap 0.875, huge 0.000.
  All 33 misses are large-magnitude prompts (24 huge-prompt tasks, 6 at
  `t0=-60`, 2 at `41`, 1 at `-31`); 6 recover with 64 extra samples (2 at
  `-60`, 2 at `41`, 1 at `-31`, 1 huge), 27 never. The remaining gap is
  magnitude extrapolation of the token choice, not search or zero-vector
  cheating.
- N2 state-MLP baselines (`policy5.py`, tanh `NIN->64->64->VOCAB`, BC
  40 iters + expert iteration 40 iters, 16 samples/prompt, 3 seeds):
  `poly_vector_value` 10,575 params gives val/interp 1.000 and strict
  wild (unseen templates, held-out extrap group) 0.400/0.325/0.475
  (mean 0.400; uniform 0.025–0.075), failing at huge `t0`
  (`999983/1000`, `-12345/17`: 0/4 each in seed 1) while solving `-60`
  and `31/7`; `matrix_spectrum` 9,291 params gives val/interp 1.000 and
  strict wild 0.850/1.000/0.900 (mean 0.917; uniform 0.000). An earlier
  0.980/1.000 wild figure came from wild reusing seen/val/interp specs
  and is withdrawn; it is not in the tree. Unique witnesses are ~1.0 per
  prompt: diversity needs a richer seed set (see N4).
- N3 program transformer (`transformer5.py`, 4 layers, d=128, 4 heads,
  ffn=256; 539,023 params G3, 542,091 G4; same 40+40 iteration budget and
  seeds as N2; `--threads 1` for bit-reproducible runs): input context is
  one grammar/flag token plus prefix tokens, with no numeric prompt
  features (the interpreter binds exact leaves). Wild 1.000 on all 3 seeds
  for both grammars (uniform 0.000–0.050); train/val/interp also 1.000.
  Unique witnesses 1.00–1.82 (G3) and 1.00 (G4).
- N4 library transfer (`library_transfer5.py`, symbolic term language,
  same MDL learner as 2MC3 M5): G1 -> G3 learns A0(a,b)=a*t+b and
  A1=A0*(1+t) (plus two constant overfit abstractions) and cuts held-out
  G3 description length 37.5% (1024 -> 640; A0 96 uses, A1 32); G1 -> G4
  is an explicit negative (0 uses, 0.0%); G3 -> G1 gives 16.7% only via a
  generic add-mul pattern; self g1 -> g1 51.4%, g3 -> g3 50.0%.
- N4 diversity (`transformer5.py --two-seeds`, two declared
  checker-verified expert forms per task: G3 (A0, A0/A1) and (A1, A0);
  G4 companion and transpose): wild 1.000 all seeds; wild unique 2.12,
  1.30, 2.85 (G3) and 2.00, 2.00, 1.45 (G4). The >= 2 distinct witnesses
  on >= 50% of wild prompts gate is met in 4 of 6 runs (G3 0.85/0.25/1.00,
  G4 1.00/1.00/0.45); it comes from the richer seed set, not novelty
  search.
- N5 round trip (`roundtrip5.py`, same propose-verify-revise shape as
  2MC4 P0, n0=16): grid round 0 0.000 on all G3 splits and 3 of 4 G4
  splits (G4 train 0.050) -> final 1.000 in 1 declared exact repair round;
  state-MLP proposer round 0 0.375 (G3 wild) and 0.900 (G4 wild) -> final
  1.000; transformer proposer round 0 1.000, no revision; 0 false accepts
  and 0 false rejects against independent oracles (Cayley-Hamilton for G4)
  in every run. 2M8 bridge integration is not started.
- Gate: `tools/audit/test_2mc5_contract.py` (113 checks, new [6/6]
  section for transformer/library/round-trip, including sampler
  accepted-implies-checker/key, mask/step legality, `lang5.check_residual`,
  proportional-distinct and G4 K=0 repair branches, D=-1/D=-2 expert-form
  fallback) runs in both `make check-2mc` and `make check`; 2MC5 README
  holds the plan, sizes, gates, N0–N5 results and open items (novelty term,
  top-k ranker, 2M8 bridge blocked by Ollama).

**Gates and docs**
- New `make check-2mc` (`tools/audit/test_2mc_contract.py`, 1201 checks):
  checker semantics, wild prompt audit, expert seeds in both grammars, GRPO
  gradient sign vs finite differences (advantage + entropy + KL), conformal
  calibration, 2MC4 filters/oracle/repair/round-trip, and C `feature_full.c`
  vs Python feature parity (compiles `feature_full.c` into a temp dir).
  Wired into `make check` and `.github/workflows/gate.yml`; the target and
  `make check` now also run `tools/audit/test_2mc5_contract.py` (113
  checks, series total 1314).
- `src/runtime/lancius_profiler.c`: `PROF_MAX` raised to `LOG_SOFTMAX_BWD + 1`
  so per-op counts no longer drop ops 79/80; `audit_profiler` now runs a
  `LOG_SOFTMAX` node (19 checks). `check_parser_parity.py` gained 9
  zero-component/scalar-multiple cases (33/33, maxdiff 0.0).
- `tools/audit/mutation_test.sh`: repaired 4 stale mutation targets (matmul
  column index, forward RoPE theta base, global-clip threshold, L4-norm
  clip). `make check-mutation` measured 2026-12-23: 19 caught, 0 survived,
  1 verified-neutral, 0 skipped (20 attempts).
- Docs updated: MANIFEST / HOW_IT_WORKS / DESPOT_TRUTH_V2 op tables and
  quantizer row, STATUS/CHANGELOG tallies, 2MC2/2MC3/2MC4 READMEs.
- Tag anomaly documented in STATUS: annotated tag `V1.3-RC2` points at
  `ddfe5a8` (2026-12-05, 2M3 bridge commit, version headers still
  v1.2.0/V1.2-Stable) and is an ancestor of `V1.3-RC1` (`efd87b9`,
  2026-12-14); it is not a released RC2 and was not rewritten.

## V1.3-RC1 - Training Framework (2026-12-14)

Release candidate for the training framework line: sparse-target LM training and
generation, the decode/sampling stack, policy optimization, dynamic shapes,
distributed execution, serving, and the interop/precision/observability
subsystems. The detailed entries below are this release's history; the
highlights are in `docs/releases/v13R1/GITHUB_RELEASE_V1.3-RC1.md`.

## Unreleased

**Creation line I: sparse token CE, WHERE, sampling, and KV-cache decode.**
The training system can now train a token language model and generate from it
without one-hot targets:

- `LANCIUS_OP_CE_TOKENS` / `CE_TOKENS_BWD` (ids 74/75): integer-target
  cross-entropy. Forward is the mean NLL over valid rows; `ignore_index`
  is carried in the node attribute. Corrupt ids (non-integer, out of
  vocabulary), non-finite logits, and an all-ignored batch fail loud as
  `NUMERICAL`; they are never silently skipped. The VJP is
  `(softmax - onehot) * grad_out / valid_rows`, gradient-checked against
  central differences at <2e-5 in `audit_creation_ops`. At V=32768 a
  160-row batch needs 1.2 KiB of ids instead of 40 MiB of one-hot rows.
- `LANCIUS_OP_WHERE` (id 76): exact-shape elementwise select, VJP masks the
  gradient to the selected operand. Serialized and round-trip audited.
- Op registry (`lancius_op_registry.h`, `lancius_op_table.def`): one
  X-macro row per opcode with name/arity/rank/flags. `lancius_op_is_backward`
  and `lancius_op_is_persistable` are now table lookups instead of a
  hand-maintained switch, and a compile-time assert pins the IR and
  model-format ids. `audit_creation_ops` walks every id and checks flag
  agreement, uniqueness of names, and model-format coverage.
- Host-side sampling (`lancius_sampling.h`): deterministic xorshift64*
  sampler with greedy, temperature, top-k, top-p (renormalized nucleus), and
  min-p decoding, plus HF-style repetition/presence/frequency penalties
  applied against the token history before truncation. `-INFINITY` logits are
  treated as masked entries (grammar filters rely on it); NaN and +inf are
  still rejected, and an all-masked row fails loud. The generation loop
  (`lancius_generate`) now has streaming (`lancius_generate_stream`),
  constrained (`lancius_generate_constrained` with a logits filter for
  grammar/allow-list decoding), and judge-and-select
  (`lancius_generate_best_of`) variants. Sampling is a session policy, not a
  graph op, so changing it never re-exports a model.
- Judge losses (`lancius_losses.h`): `lancius_bce_with_logits` (stable
  max/abs form) and `lancius_margin_ranking` composed from differentiable
  primitives, so a recognition model trains through the ordinary autodiff
  path. Both are forward-checked against closed forms and gradient-checked
  against central differences in `audit_creation_ops`.
- Likelihood scoring (`lancius_decode_score_sequence`): sums next-token
  log-probabilities of a sequence under a decode session; usable as the
  score callback for best-of-N reranking.
- Batched decode: `lancius_kv_cache_create_batched` stores
  `[batch, max_seq, heads, dim]` with independent per-sequence lengths
  (`append_at`, `append_batched`, `seq_len_at`, `buffer_at`);
  `kernel_attention_kv_cache_batched` / `kernel_gqa_kv_cache_batched` run one
  query per sequence; the scheduler routes `[batch,H,D]` attention/GQA and
  per-sequence RoPE positions; the decode session gains
  `lancius_decode_session_create_batched` / `step_batched`; and
  `lancius_generate_batched` drives it with per-row EOS. Audited
  bit-identical to per-sequence sessions and generation.
- `train_create_judge`: one shared transformer body with a creation head
  (sparse CE) and a judgement head (BCE-with-logits), trained jointly on a
  valid/corrupted equation corpus; then the decode session is used for
  judge-guided best-of-N. The gate requires held-out judge accuracy >= 0.95,
  best-of accuracy >= 0.9, and best-of >= raw sampling.
- Mixed-precision storage (`lancius_graph_set_activation_dtype`,
  `lancius_ir_autodiff_mixed`): intermediate activations can be stored as
  FP32 (halving their memory) while every op still computes in FP64 on
  widened operands. Weights, the loss, and harvested gradients stay FP64, so
  there is no loss scaling and each op is exact. FP64 consumers of FP32
  activations are widened transparently, and the wrapper only rewrites the
  executing node's own operands, so parallel wave execution is safe.
  `audit_mixed_precision` proves forward equivalence, bit-exact FP32
  rounding, gradient agreement with the FP64 graph, matching SGD
  trajectories, and bit-identical serial/parallel execution.
- Loader transform + prefetch (`lancius_data_iter_set_transform`,
  `lancius_data_iter_enable_prefetch`): a per-row transform hook, and a
  one-batch lookahead on a worker thread so gathering and transforming
  overlap with training. Audited: prefetched batches are identical to the
  plain iterator's in the same order, the transform runs once per row on
  both paths, an epoch restarts with the worker running, and a failing
  transform stops the epoch with an error.
- Sequence packing (`lancius_pack_sequences`, `lancius_pack_mask`): variable-
  length sequences are concatenated into fixed rows with per-source segment
  ids (padding is segment 0), and a block-diagonal causal mask keeps packed
  sequences from attending to each other. Audited in audit_train_framework
  (85/85): concatenation, lengths, segment ids, cross-segment masking, causal
  order, fully masked padding, and the over-long / too-few-rows contracts.
- BPE tokenizer training (`lancius_bpe_train`,
  `lancius_tokenizer_load_bpe`): learns byte-level merges (most frequent
  adjacent pair, repeated), writes the escaped vocabulary and merge files,
  and encoding applies merges by rank (the standard algorithm) instead of
  greedy longest match. Round-trip, shrink and first-merge checks are in
  audit_creation_ops.
- Profiler (`lancius_profiler.h`): per-op wall time and call counts from a
  thread-local hook in the serial executor (one TLS read per node when
  off), with a sorted report. Audited: profiled execution is bit-identical
  to the unprofiled run, counts equal the scheduled node counts, and the
  totals agree.
- Metrics (`lancius_metrics.h`): a tag recorder with a JSONL writer and a
  TensorBoard-compatible event writer implemented from scratch (protobuf
  Event encoding, TFRecord framing, Castagnoli CRC32C with the standard
  check value 0xE3069283). Audited by independently parsing the written
  events back and by corrupting a byte to prove the CRC catches it.
- Native FP32 compute (forward): float kernels for exact-shape add/sub/mul,
  GELU, softmax, RMSNorm, tanh/exp/sigmoid, batched matmul, batched
  transpose and fused causal attention, dispatched by the scheduler when
  every operand is already FP32. With batched matmul native, the whole
  composed SDPA training-attention chain runs in FP32. The FP32 backward
  kernels (relu/gelu/tanh/exp/log/sigmoid/softmax VJPs) are native too, so a
  mixed-precision training graph computes most of its elementwise backward in
  FP32; the attention backward kernels (dQ/dK/dV) are native FP32 too. The
  FP64 accumulation and the optimizer stay exact. Ops without a native kernel
  keep the exact widen-compute-round path, and FP32 matmul keeps its FP64
  accumulation. Audited: each kernel matches its FP64 counterpart on
  widened inputs, and a softmax -> GELU -> RMSNorm chain executes natively in
  FP32 with the result matching the FP64 twin. Backward still computes in
  FP64.
- ZeRO-1 optimizer sharding (`lancius_optimizer_shard_group`,
  `lancius_optimizer_gather_params`): each rank keeps the m/v state for
  1/world of a group's parameters, steps its slice, and broadcasts the
  updated values so every rank ends with the full model. The trainer gathers
  automatically when the optimizer is distributed. Audited with two forked
  ranks: each holds half the parameters and state, and the gathered weights
  equal a serial AdamW step exactly.
- Gradient hooks (`lancius_training_graph_add_grad_hook`,
  `lancius_training_graph_apply_grad_hooks`): up to 8 post-backward callbacks
  over every harvested gradient node (inspect, clip, log). Audited: the hook
  sees every live gradient, its clipping is visible in the results, an
  aborting hook fails the pass, and the list is bounded.
- Anomaly detection (`lancius_schedule_execute_anomaly`): an opt-in debug
  executor that scans each node's output for NaN/Inf, reports the first
  offender (node id, opcode, element) and stops with NUMERICAL. Audited: an
  overflowing exp is caught with its node named, while the same graph runs
  silently without the mode.
- Per-sample gradients (`lancius_ir_autodiff_seeded`,
  `lancius_per_sample_grads`): the backward can start from a caller-supplied
  seed instead of the constant 1, and looping one-hot seeds yields each
  sample's gradient (the practical core of vmap for parameters). Audited in
  audit_train_bwd: each row equals the analytic 2(x.w - y)x and the rows sum
  to the summed-loss gradient.
- Higher-order gradients (`lancius_ir_autodiff_grad`, `lancius_second_grad`):
  the backward graph is itself differentiable, so differentiating a gradient
  node gives second-order derivatives (Hessian-vector products, penalties).
  `lancius_training_graph` now keeps the forward->clone map. Exact second
  derivatives are audited for x^3 (6x) and x^4 (12x^2); a VJP that uses a
  backward artifact (tanh -> TANH_BWD) is refused loudly with INVALID_MODEL
  rather than returning a wrong value.
- Symbolic dimensions (`lancius_graph_declare_symbol`,
  `lancius_graph_set_symbol`, `lancius_graph_symbol`): named symbols are
  declared on INPUT axes and rebound through propagation; an inconsistent
  value is rolled back so the graph stays valid. Audited: rebinding equals a
  fresh build at the new value, unknown symbols are rejected, and the
  rollback restores both the symbol and the input shape.
- Dynamic shapes (first slice): `lancius_node_set_input_shape` plus
  `lancius_graph_propagate_shapes` re-derive every node's shape from new
  INPUT shapes in topological order. Ops whose output shape is a function of
  their inputs follow the new shapes; ops with literal shape attributes
  (broadcast target, slice length, reshape spec) keep the attribute and are
  accepted only when it stays compatible; unsupported ops (including every
  *_BWD artifact -- rebuild autodiff per shape) fail loud. RESHAPE now keeps
  its literal spec in axes[] so propagation can re-validate it.
  A per-shape plan cache (`lancius_shape_cache`) keys memory plans by the
  INPUT shape signature and respecializes on every call, so a serving loop
  reuses plans across recurring shapes (audited: hits, LRU eviction,
  counters, and static execution driven by a cached plan is bit-identical
  to a fresh build).
  `lancius_reshape_infer` (one dimension given as 0, NumPy -1) keeps its
  sentinel spec through v2 save/load, so a [B*S,D] flatten respecializes;
  conv/pool shape rules are included. `audit_dynamic_shapes` (87 checks) uses
  the builders themselves as the oracle: propagation to shape B must equal a
  fresh build at B node by node, executed outputs must be bit-identical, and
  a full training graph is respecialized end to end (propagate, rebuild
  autodiff, execute) with a bit-identical loss and gradients matching a fresh
  build (norm-gamma reductions are thread-order dependent, hence a 1e-12
  bound there). Rebuild the schedule (and static plan) after propagating.
- Distributed execution (`lancius_distributed.h`): a hand-written TCP ring
  communicator (no MPI, no network library) with all-reduce (sum/max/min),
  broadcast and barrier; `lancius_dist_from_env` builds it from
  `LANCIUS_RANK`/`WORLD`/`HOSTS`/`PORTS` for multi-process launches. The
  trainer averages gradients across the ring
  (`lancius_trainer_set_distributed`) before clipping and the optimizer step.
  `audit_distributed` forks a real 4-rank ring and verifies every collective,
  proves a 2-rank data-parallel step equals the serial union step exactly,
  and checks that an unreachable peer fails instead of hanging.
  `tools/run_distributed.sh` launches ranks locally.
- HTTP serving (`serve_lancius`): a POSIX-socket inference server over a saved
  decode graph with `GET /health`, `POST /generate` (sampling options,
  best-of), and `POST /score` (sequence log-probability). Hand-written HTTP
  and JSON layers, no server or JSON library; the decode session is
  mutex-guarded and reset per request. `tools/audit/audit_serve.py` gates the
  contract, including concurrent requests and clean SIGTERM/SIGINT shutdown.
- INT8 matmul: the scheduler's mixed-precision matmul (dynamically
  quantized activations against a quantized weight) now runs through a
  homemade AVX2 kernel (`kernel_matmul_int8`) with int64 accumulation -
  int32 lane sums are widened every 64 terms, so any K is exact.
  `lancius_quantize_graph` also quantizes 2D weights, but only when every
  consumer uses them as the right operand of a MATMUL, so activation inputs
  stay FP64. The external oracle checks the kernel against an int64 NumPy
  reference and measures its distance from the FP64 product.
- Gradient checkpointing: `lancius_ir_autodiff_checkpointed(g, loss, segment)`
  recomputes each forward segment just before its VJPs, so only segment
  boundaries stay live. `lancius_ir_schedule_ordered` preserves the
  construction order that keeps a recompute next to its VJPs (the default
  ASAP schedule hoists it and saves nothing - the audit keeps that as a
  negative control). Loss and every gradient are bit-identical to plain
  autodiff; the planned peak on the 64-layer audit model drops to 0.52x
  (ASAP control: 1.01x).
- Per-row NLL and advantage-weighted CE (policy/ranking primitive):
  `CE_TOKENS_ROWS` (77) returns [R,1] negative log-likelihoods (0 for
  ignored rows) and `CE_TOKENS_ROWS_BWD` (78) is its VJP
  `(softmax - onehot) * grad_rows[r]`; both are wired through the registry,
  scheduler, autodiff, v2 serialization and shape propagation.
  `lancius_advantage_ce` composes them into `mean_r(A_r * nll_r)`, the
  GRPO/PPO-style objective (no separate RL engine needed). Audited against
  closed forms, central differences, ignored rows and OOV ids.
- JSON grammar front-end (`lancius_grammar.h`): `lancius_json_char_dfa(depth)`
  is the RFC 8259 value grammar as a character DFA with bounded nesting,
  full string escapes and number forms; `lancius_char_dfa_match` walks a text
  through any char DFA. Compiled against a vocabulary it gives JSON-
  constrained decoding. Audited on 14 valid and 12 invalid documents plus
  token-mask probes at four structural states.
- Grammar compilation (`lancius_grammar.h`): a character-level DFA
  (`lancius_char_dfa`) is compiled against a tokenizer's vocabulary into a
  token DFA (`lancius_token_dfa_compile`). A token-DFA state is the set of
  possible character states after its tokens (token boundaries make the
  match nondeterministic), a token is allowed when a member can consume all
  of its bytes, and a state accepts when any member does. The tokenizer now
  exposes a token's bytes (`lancius_tokenizer_token`). Audited on
  [0-9]+(\+[0-9]+)*: the compiled grammar masks '+' at the start and 'x'
  always, forces "12 + 12" from a '+'/'12'-preferring model, and rejects a
  state cap that is too small.
- Grammar-constrained decoding (`lancius_grammar.h`): a token-level DFA
  (dense transition table with a hard size bound) exposed as a
  `lancius_logits_filter_fn`. The filter recomputes the state from the token
  history each call and masks disallowed tokens with -INFINITY; a history
  that left the DFA or a dead-end state fails loud. Audited on the language
  a+ b* c EOS*: the grammar forces a valid sequence even when the model
  prefers an invalid token, and invalid histories are rejected.
- Reusable layers (`lancius_layers.h`): causal multi-head self-attention,
  cross multi-head attention (separate K/V projections), an MLP block, and a
  pre-norm transformer block with residuals - all composed from IR
  primitives with inferred reshapes, so they follow respecialized shapes.
  Audited against naive multi-head references, with a central-difference
  gradient check on the block.
- Beam search (`lancius_generate_beam`): batched decode session with
  2 * beam_width slots (current/next halves), per-slot KV-cache copies
  (`lancius_kv_cache_copy_at`, `lancius_decode_session_copy_slot`), EOS
  hypotheses kept aside, and the best raw cumulative log-probability
  returned. Audited against exhaustive enumeration of the same model.
- PPO trainer (`train_ppo`): the value-head loop over the PPO primitives.
  SFT, then per iteration: sample one completion per prompt, run the policy
  forward for per-token log-probs and values, reward the answer with an
  exact checker, compute GAE advantages (normalized across the rollout) and
  returns, and run several minibatch epochs of clipped surrogate + clipped
  value loss (the clip is the trust region; there is no KL controller).
  Gate: exact match 0.88 -> 0.92.
- Pairwise reward loss (`lancius_pairwise_reward_loss`): Bradley-Terry
  -log sigmoid(chosen - rejected), the objective a reward model trains
  with; audited against its closed form and central differences.
- DPO trainer (`train_dpo`): preference pairs (valid vs corrupted equations)
  trained with `lancius_dpo_loss` against a frozen reference. The policy
  graph runs both pair members in one batch (chosen rows first) and slices
  the halves, so a single body serves both. Gate: preference accuracy
  0.875 -> 0.953 (2 SFT epochs).
- Fixed the reference snapshot in both RL trainers: the reference tree is
  copied positionally (`sync_tree`). `train_grpo`'s reference had been left
  randomly initialized (an earlier patch silently did not apply), and a
  name-based lookup could not have worked anyway because unqualified
  parameter names are ambiguous across layers. With the correct anchor,
  GRPO reaches exact match 1.0 (was 0.96).
- GRPO trainer (`train_grpo`): the trainer-level loop around the policy
  objectives. SFT on the equation language, a frozen reference snapshot,
  then group-relative optimization: sample G completions per prompt from the
  decode session, reward with an exact checker (RLVR), group-normalize into
  advantages, and train with advantage CE + beta * KL(reference). Gate:
  post-GRPO exact match 0.96 vs 0.88 before (default seed). It also forced a
  real fix in its own builder: a second graph over one module must bind the
  existing parameters, not create duplicates (the decoder was reading the
  original weights while a duplicate copy trained).
- PPO primitives: `lancius_gae` (generalized advantage estimation, the
  canonical discounted-delta recursion, audited against the closed form
  A_t = sum_l (gamma lambda)^l delta_{t+l}) and `lancius_ppo_value_loss`
  (clipped value loss via RELU max/min, closed-form and gradient audited).
- RL objective builders (`lancius_losses.h`): `lancius_grpo_loss`
  (advantage CE + beta * mean KL to a reference), `lancius_ppo_loss` (clipped
  surrogate over exp(old_nll - nll), with the clip and min expressed through
  RELU so no comparison op is needed) and `lancius_dpo_loss` (pairwise
  preference over policy/reference log-prob differences). They are graph
  compositions, so they train through the ordinary VJPs; each is audited
  against its manual formula and central differences.
- Weight tying (`lancius_module_add_tied_param`,
  `lancius_param_accumulate_grad`): a named alias sharing another parameter's
  data/grad. Aliases are skipped by zeroing, gradient scaling, optimizer
  groups and state dicts (the owner is the single source of truth), and the
  audit proves one optimizer update and a single free.
- Self-consistency decoding (`lancius_generate_majority`): sample N
  completions, extract a discrete answer from each with a caller callback,
  and return the first completion carrying the most frequent answer (ties go
  to the earliest). Audited for the mode, the vote count and the zero-sample
  contract.
- Policy-training helpers: `lancius_kl_rows` (per-row KL between policy and
  reference logits, [R,1], the reference term of a GRPO/PPO objective) and
  `lancius_rejection_sample` (STaR-style: draw N completions, score them,
  keep up to M passing a threshold, packed with their lengths). Both are
  audited: KL against its closed form plus a central-difference gradient
  check, rejection sampling for acceptance limits, scoring count and
  first-candidate determinism.
- Parameter-owning layers (`lancius_layer_t`): a layer owns its module
  subtree and weights (RMSNorm, MHA, GQA, MLP, transformer block, cross-MHA,
  decoder block), initializes them from an RNG, and builds its own graph
  slice by binding them. Forward builds are bit-identical to the
  function-based layer with the same weights; conditional layers take a
  memory tensor and mask. This closes the module-system gap in the layer
  library.
- Cross-attention from primitives: `lancius_cross_attention_sdpa(q [Tq,H,D],
  kv [Sk,H,D], mask [Tq,Sk])` unrolls heads over the existing batched matmul
  and softmax VJPs, giving encoder-decoder conditioning without a new op.
  Parity-checked against a naive reference.
- Masked fused attention: `lancius_attention_masked` adds an optional
  additive [seq,seq] mask operand to the fused causal ATTENTION op, forward
  and backward. -INFINITY fully masks a position, and a fully masked row now
  emits zeros instead of NaN (the online softmax skips the all-masked
  update). Masked backward kernels are wired through autodiff, v2
  serialization keeps the 4th operand, and a mask bound to a KV cache is
  rejected (padding would enter the cached history). Audited against the
  naive O(S^2) reference, gradient-checked, and round-tripped.
- FP32 KV cache: `lancius_kv_cache_create(..., LANCIUS_DTYPE_FP32)` stores K/V
  as float (half the bytes) for the contiguous single and batched caches; the
  scheduler widens per step. The paged cache stays FP64-only.
- Paged KV cache and continuous batching: `lancius_kv_cache_create_paged`
  stores [block_size, heads, dim] blocks allocated on demand from a pool
  shared by the batch, with per-sequence block tables
  (`append_at`, `reset_at` returns a slot's blocks). `ATTENTION` and `GQA`
  decode against the pool (`kernel_*_paged[_batched]`), bit-identical to the
  contiguous cache. `lancius_decode_session_create_batched_paged` exposes it,
  and `serve_lancius --batch B [--paged BLOCK]` runs a continuous-batching
  engine: a worker admits queued requests into freed slots, advances up to B
  sequences per step with per-request samplers (so output is independent of
  co-batching), and resets finished slots.
- KV-cache execution: `ATTENTION` with a bound cache now appends prefill K/V
  when `q_seq == kv_seq` and appends the current token before attending when
  `q_seq == 1`; RoPE positions come from the cache's active length during
  decode (0 during prefill). Prefill and single-token decode are bit-identical
  to full-context attention on the same inputs (`audit_creation_ops`).
- `GQA` now has the same cache contract: the cache stores KV heads
  (`kernel_gqa_kv_cache`), prefill appends the prompt and decode appends one
  token before attending over the grouped history. Verified against
  full-context GQA and against a NumPy grouped softmax in the external oracle.
- Decode session (`lancius_decode.h`): introspects a 1-token graph for its
  token/position inputs and `[1,V]` output, binds one KV cache per
  ATTENTION/GQA node, and binds the same cache to the RoPE nodes feeding each
  layer so decode rotations use the absolute position instead of 0. Exposes
  `step` plus a `lancius_logits_fn` adapter. No model-format change: a decode
  graph can be saved with the v2 writer, reloaded, and driven generically.
  `train_generate` now saves and reloads its decode graph on every run before
  generating.
- `train_generate`: end-to-end gate that trains the induction/copy task with
  sparse CE (4 epochs, ~20s), then builds a 1-token decode graph sharing the
  trained buffers, saves it, reloads it, constructs a decode session, and
  drives it through `lancius_generate`. It requires held-out induction
  accuracy >= 0.95, generated-copy accuracy >= 0.95, and 64/64 token parity
  between cache decode and teacher-forced greedy decode. Wired into
  `make check`; the new audit also runs in `make check-sanitizers`.
- Op-coverage audit (`tools/audit/audit_op_registry.py`): source-level check
  that the IR enum, the metadata table, the autodiff VJP phase, the model-format
  ids, and the v2 loader cases stay in agreement. Wired into `make check`.
- `lancius generate <decode.lancius> --prompt IDS [--tokens N] [--temp T]
  [--top-k K] [--top-p P] [--seed S] [--eos ID] [--max-seq N] [--vocab FILE |
  --bytes] [--prompt-text S]`: loads a saved 1-token decode graph, creates a
  decode session, samples, and prints the prompt / full output / generated
  ids. With `--vocab` or `--bytes` it also prints decoded text and accepts
  `--prompt-text`. It refuses out-of-vocabulary prompts, position overflow,
  malformed ids, and non-decode graphs before generating.
  `tools/audit/audit_cli_generate.sh` gates the verb with deterministic echo
  fixtures (id and byte level) plus error-contract checks; wired into
  `make check`.
- Tokenizer (`lancius_tokenizer.h`): byte-level (id == byte, vocab 256) and
  vocabulary-file (one token per line with `\\ \n \r \t \xHH` escapes,
  greedy longest match) encode/decode. Strict: duplicate/empty tokens,
  unknown ids, unencodable text, and short buffers fail loud.
- `train_text_lm`: byte-level LM on real text (default
  `data_text/prm800k_phase1_train.jsonl`, 128 KiB). Trains with sparse CE,
  measures held-out bits per byte (gate <= 5.0; 2 epochs reach ~1.8 vs 8.0
  uniform), exports/reloads the decode graph, and samples 56 bytes through
  a decode session. Wired into `make check` and the sanitizer sweep.
- Weight interop (`lancius_safetensors.h`): strict safetensors reader/writer.
  The reader validates the JSON header (duplicate names, overlapping ranges,
  out-of-bounds offsets, unknown dtypes and size mismatches all fail loud),
  converts F64/F32/F16/BF16/I64/I32/I16/I8/U8/BOOL to FP64, and can bind a
  named tensor straight into a graph INPUT node. The writer emits aligned
  headers atomically (mkstemp + rename). `tools/audit/audit_safetensors.py`
  proves both directions against a NumPy-built file in `make check`.

Boundary: FP64 only; one cache per layer; cached-attention backward is not
defined (inference path); no batched/streaming decode, FP32 cache, or
serving. The tokenizer has no BPE training and the CLI still speaks token
ids unless `--vocab`/`--bytes` is given. safetensors support is FP64
conversion only (no zero-copy F32 execution).

**2M5 new mathematics: evidence-theoretic gate + traversal.** The AFDE
gate moves from fixed thresholds to SPRT (Wald) evidence accumulation
over clone verdicts with a HARQ-style discounted ledger across FDE
iterations, value-of-information triggering in the undecided zone, and
conformal per-family acceptance thresholds (1% false-accept calibrated
on held-out data). Family choice in the loop is deterministic
D-optimal-lite scoring (no LLM planner call when signal exists); clone
verdicts combine by log-opinion pooling when genuinely distinct;
identical queries are memoized; revision loops stop on cycle/stall
detection. Graph traversal becomes multigrid (coarse-to-fine strides)
+ deterministic hash-jump expander edges + heat-kernel random-walk
endpoints. Graph memory x-coordinates gain a spectral (Laplacian
eigenmap Nyström) axis — measured *below* predicate bits for label
purity, retained for traversal geometry — and diagnostics
(`tools/audit/sheaf_coherence_2m5.py`, `persistence_2m5.py`) find the
sheaf condition vacuous at saturated verdicts but 4–6 disconnected
solution basins per family.

**Creation-model training (`train_create`).** Every trainer in the tree
previously trained judgement models only (classifier head + cross-entropy
+ argmax metrics). The new `train_create` trainer trains CREATION models:
continuous outputs under an MSE objective with a linear head — conditional
generation (context → artifact) and autoencoding (context → recreated
context through a bottleneck). It reuses the audited components
(`lancius_mse` autodiff VJP, `lancius_sgdm_step`, global-norm clip,
warmup-cosine LR), applies `--seed` correctly, drops partial tail batches
instead of target-duplicating them, selects checkpoints by validation MSE,
and exports self-contained raw-in/raw-out `.lancius` graphs (input/output
normalization folded into the exported weights; round-trip verified at
~1e-15). Tested end-to-end in `tools/audit/test_train_create.py`
(conditional test MSE 0.032 vs ~1 predict-mean baseline; autoencode
reconstruction MSE 0.012 through a 3-wide bottleneck).
Known boundary: autoregressive TOKEN creation still needs a shifted-
sequence training loop on top of it (teacher forcing over token batches);
`LANCIUS_OP_EMBEDDING` itself is now fully implemented — builder,
forward kernel, scatter-add backward, autodiff wiring, serialization —
and gradient-checked in `examples/audit_embedding_bwd.c` (maxdiff 3e-17
vs hand derivation; save/load round-trip exact). Continuous creation is
trainable today; the sequence trainer is the remaining piece.

**Unified judgement+creation trainer (`train_unified`) and EMBEDDING.**
`LANCIUS_OP_EMBEDDING` is now implemented end-to-end (builder, forward
kernel with loud id validation, scatter-add backward, autodiff clone +
VJP wiring, v1/v2 serialization) and gradient-checked
(`examples/audit_embedding_bwd.c`, maxdiff 3e-17). `train_unified` trains
a shared trunk with a judgement head (smeared ordinal CE) and a creation
head (MSE reconstruction) under one joint loss, plus an on-policy loop:
created vectors are relabeled by the exact sparse-label oracle in C and
judge/oracle disagreements become next-epoch hard negatives — the
generator's own distribution, labeled by ground truth, which no
learned-judge-only stack can do. Both heads export (judge: normalized
contract; create: folded raw-in/raw-out) and round-trip verify.

**C replacements for hot Python paths; assembly dot kernel.**
The live verification feature core (`verifier5.check` +
`row_features_i6` sparse predicates) is ported to C
(`generation_2/2M/2M1/feature_accel.c`, exact rational equality via int64
num/den + `__int128` cross-multiplication), bit-exact against the Python
path over the contract battery and ~1.7× faster on the live
`extract_features` path (plus a canonical-steps cache). `examples/avx_dot.h`
adds an AVX2/FMA assembly dot product (runtime CPU-gated, scalar
fallback) used by the trainers' manual forwards with transposed
(contiguous) weights; `examples/audit_avx_dot.c` pins correctness
across size boundaries. Honest bench note: on L1-resident data the asm
kernel is at parity with GCC's auto-vectorized loop — the transpose is
the reliable win, the asm is kept correct and available.

## V1.2-Stable (2026-12-02) — stable release of the 1.2 cycle; cross-compiler and cross-architecture hardening

V1.2-Stable consolidates the `v12R2` milestone and the V1.2-RC3.x point
releases into the stable 1.2 release. The v2 model format, stable C ABI, and
numerical definitions are unchanged from V1.1-Stable; retrained weights and
loss trajectories from the RC3.x line carry forward unchanged.

**Identity:** tag `V1.2-Stable`, `LANCIUS_VERSION_STRING "v1.2.0"`,
`LANCIUS_VERSION_PHASE "Stable"`, `LANCIUS_VERSION_PUBLIC "V1.2-Stable"`,
numeric 1.2.0, milestone 12.

**Cross-compiler hardening.** All 67 translation units in `src/` and
`examples/` compile clean under the extended strict flag set (`-Wall -Wextra
-Wpedantic -Werror -Wcast-align -Wcast-qual -Wwrite-strings -Wformat=2
-Wlogical-op -Wmissing-declarations -Wmissing-prototypes -Wnested-externs
-Wold-style-definition -Wpacked -Wpointer-arith -Wredundant-decls -Wshadow
-Wstrict-prototypes -Wswitch-default -Wswitch-enum -Wundef -Wunused -Wvarargs
-std=c11 -fPIC -fopenmp`) at both `-O1` and `-O3 -mavx2 -mfma` on GCC 13,
GCC 14 and GCC 15, and on Clang 18 against its compatible flag subset. Portability
defects fixed (behaviour-neutral on 64-bit): `(uintptr_t)` offset casts,
`_POSIX_C_SOURCE 200809L` where `clock_gettime` is used, an ILP32-safe
autodiff capacity guard, `PRIu64` handle printing, removed dead locals,
pinned `v2_header` layout via `_Static_assert`, and a makefile that derives
`-mavx2 -mfma` from `$(CC) -dumpmachine` instead of assuming an x86-64 host.

**Cross-architecture hardening.** Verified end to end:
- aarch64 (`gcc-aarch64-linux-gnu` 14.2.0): 67/67 compile-clean, 43 ARM64
  binaries cross-built, 7 smoke binaries pass under qemu-user;
- x86 32-bit ILP32 (GCC 14.4.0 `-m32`): 67/67 compile-clean;
- CMake static + shared builds green under GCC 14 and GCC 15.

**Validation:** `make check`, `make check-long`, `make check-sanitizers`,
`make check-ubstrict` (29 clean / 0 findings), `make check-physics` (56
checks / 0 failures), `make check-mutation` (17 caught / 1 neutral / 0 holes /
2 skipped coverage gaps), external oracle 46/46 kernels, 45/45 graph ops,
169/169 train-lib, 11/11 conv2d, 13/13 reductions+softmax — all green on GCC
13, 14 and 15. Full tally in `STATUS.md`.

**Documentation:** consolidated index `docs/INDEX.md`; canonical stable notes
`docs/releases/v12R2/GITHUB_RELEASE_V1.2-Stable.md`; all historical docs
bannered as superseded; `KNOWN_LIMITATIONS.md`, `MANIFEST.md`, `SECURITY.md`
and `CONTRIBUTING.md` updated for the stable line; `generation_1/I7/corpus/`
and `generation_1/I7/models_verified/` gitignored (generated corpora, not
committed).

Release record: `docs/releases/v12R2/GITHUB_RELEASE_V1.2-Stable.md`.

## V1.2-RC3.4 (2026-11-25) — compact I6 flagship, expanded audit, training math corrections

RC3.4 replaces the withdrawn RC3.3 I6 headline with a fresh four-expert model
set and publishes its complete training and audit bundle. It retains the v2
model format and stable C ABI. Training/runtime numerical behavior is
corrected in this point release, so training losses and updates can differ
from earlier releases.

- **Compact I6 flagship.** Four 65→128→64→5 tanh experts, 17,029 parameters
  each (68,116 across the family), train from fresh initialization on a
  sparse seven-predicate schema. The 233,381-row corpus holds out whole
  algorithms by family; the scaler is fit only on training algorithms, I3
  warm starts are rejected, and the validation-selected logit scale is
  folded into each exported model. Outputs are five-level verdicts and
  continuous expected-level scores. These models judge checker-derived
  features; they do not parse questions or solve free-form math.
- **Held-out measurements.** All four families pass overall and local-step
  continuous MAE and independently computed per-row MSE below `1e-3`. The
  expanded stress harness samples 1,000 valid builder inputs for each of 150
  algorithms, then crosses each input with all realizable verdict classes.
  Each expert exactly matches 741,544 overall and 2,785,441 local-step
  generated labels; all 68,056 condition slices have 100% exact-class
  agreement. There were 57,300 unique sampled algorithm/parameter vectors,
  six explicit edge inputs, zero build/candidate failures, and 8,482
  unrealizable requests recorded and excluded. The generated-label results
  are not a human-annotated or end-to-end math-solver benchmark.
- **Complete I6 assets.** The GitHub release attaches the four exported
  `.lancius` experts, best/last checkpoints and trainer logs, the exact
  `corpus_verified/` dataset and train-only normalizer, and the full
  scenario/step manifests and condition metrics from the expanded sweep.
  The archive includes a per-file SHA-256 manifest and use notes.
- **Training math and numerical stability.** Cross-entropy now evaluates
  fully in shifted-logit space and its VJP handles non-normalized finite
  nonnegative target rows. MSE uses an independently correct mean of squared
  row errors with scaled accumulation; gradient clipping uses scaled sum of
  squares so large finite gradients can still be clipped. Invalid/non-finite
  intermediates fail with numerical errors. Degenerate warmup schedules use
  the defined cosine schedule. Replayed fixed-batch tail rows are weighted
  so their contribution remains the exact mean over real rows; I6 loss
  reporting follows the same rule.
- **Trainer/evaluation corrections.** I4 average precision groups tied
  scores, Cohen's kappa uses true and predicted class marginals, and MNIST
  and CIFAR-10 evaluate their final partial batches. Tanh examples use
  Glorot scaling; CIFAR uses the shared global-norm clipper. I1–I3 retain
  their legacy `mean_rel` feature contract while I6 uses its separate sparse
  feature builder and matching `[-8,8]` input clamp.
- **Obsolete external data integration removed.** Its submodule, bridge code,
  sample trainer, audit, make targets, dependencies, and ignore rules are
  removed.
- **Documentation and audit records.** Release status, compatibility notes,
  limitations, model card, current research plan, and per-condition accuracy
  tables now distinguish the historical RC3.3 model from the RC3.4 model.
  The original RC3.3 metric claims remain explicitly withdrawn.

The complete release record is in
`docs/releases/v12R2/GITHUB_RELEASE_V1.2-RC3.4.md`; detailed I6 measurements
and the scope limit are in `generation_1/I6/README.md`.

**Verification:** `make check` passes (all 44 build targets present); all
modified I6 Python modules pass `py_compile`; the expanded stress run passes
its strict metric, condition-coverage, and perfect-accuracy gates.

## V1.2RC3.3 (2026-11-23) — corpus label-noise floor removed; I6 metric claims corrected

RC3.3 cuts from the unchanged v12R2 core — no format break, no ABI change,
no numerical behaviour change — and carries the I6 label-noise floor removal
and all-4-expert training as its headline content:

- **Corpus label-noise floor removed.** `make_candidate` could not realize
  `+0.5` for a 1-step derivation (it bumped the only step, which is the
  final one) and its `0.0` omission range was empty for a lone step. The old
  corpus therefore had 577 train / 145 test overall rows whose labels
  contradicted their measurements, all at `nsteps == 1`. `verifier5.level_realized`
  is now the single source of truth used by both the generator and the
  evaluator, and `emit()` refuses to write an unrealized level. Audit:
  **0 unrealizable overall labels** across 11,349 train / 3,655 test feature
  keys; the overall verdict is therefore an exact function of the measured
  features, and the Bayes floor is zero.
- **Feature 57 is now `n_wrong` (count of non-exact present steps), not
  `mean_rel`.** `mean_rel` shrinks as `1/n_steps`, so one wrong step in a
  12-step chain looked almost like a clean chain after normalization and the
  `+0.5/+1` boundary landed between `n=11` and `n=12`. The count keeps the
  same "one step is off" signal at every chain length. The input is still
  65-wide.
- **Continuous verdict:** `run_big_i6.py` now reports the expected level
  under the 5-class softmax, clipped to `(-1+1e-6, 1-1e-6)`. `-2` is
  reserved for non-logic faults and is returned by
  `continuous_verdict(..., fault_code=...)` before the logic readout.
- **I6 metric headline withdrawn after audit.** The published sub-millilevel
  MAEs were computed from argmax class labels, not the continuous expected
  level. The published MSE values were estimated as `MAE²`, which is not the
  mean of squared per-row errors. A direct continuous-output audit found MAEs
  from 0.0036 to 0.4209 across the saved experts and evaluation paths; none
  established the `1e-3` target. The trainer now computes continuous MAE and
  true per-row MSE from expected softmax levels; the saved artifacts still
  need a fresh evaluation/retraining run before new headline metrics are
  published. Training settings remain historical provenance, not proof of
  those targets.
- **Trainer sampling fixed:** `OVERALL_REPEAT=4`, `POS_REPEAT=1`. Shuffle
  before hard-negative replacement so the repeated verdict rows are not
  wiped out.
- **Sequential orchestration:** `orchestrate_i6.py` defaults to one trainer
  at a time on a laptop-sensitive thermal profile.
- **Documentation consolidation:** `README.md`, `STATUS.md`, `MANIFEST.md`,
  `KNOWN_LIMITATIONS.md`, `generation_1/README.md`,
  `generation_1/I6/README.md`, and `I6_TRAINING_STATUS.md` are aligned to
  the RC3.3 state (I6 shape `65->4096->2560->5`, `corpus_clean/`,
  `models_clean/`, four-family results, continuous verdict). Added
  `docs/releases/v12R2/GITHUB_RELEASE_V1.2-RC3.2.md` and
  `GITHUB_RELEASE_V1.2-RC3.3.md`.

## V1.2RC3.2 (2026-11-06) — I6 flagship verifier lands; I5 rules engine enters tree

RC3.2 cuts from the unchanged v12R2 core — no format break, no ABI change,
no numerical behaviour change — and carries the I5/I6 model-lineage batch as
its headlining content:

- **I6 flagship verifier** enters the tree as the RC3.2 front page:
  `examples/train_i6.c` (65->4096->2560->5 CE trainer, warm start from the I3
  ALU pool via `--init-from`, pinned `--mu-sd` normalizer, hard-negative
  mining with `--hard-negative-frac`/`--hard-negative-start`, persistent
  training graph, checkpoint/resume, `--verify-lancius` round-trip),
  `generation_1/I6/gen_data_i6.py` (expanded 150-algorithm corpus, 8000
  rows/level, hard-negative mining vs I3 ALU pool, deeper LONG derivations,
  rebalanced regimes), `generation_1/I6/run_big_i6.py` (head-to-head vs all 12
  I3 ALUs on identical cells), `generation_1/I6/paths.py` (repo resolution,
  pinned normalizer, lancius locator), `generation_1/I6/README.md` (full
  reproduce instructions), `examples/train_i6.c` linked in the makefile.
  corpus/, models/, results_big/ are gitignored as generated/trained artifacts.
- **I5 rules engine** enters the tree:
  `examples/train_i5.c` (generic decision-surface trainer, CE loss, persistent
  graph, row-agnostic export), `generation_1/I5/run_big_i5.py` (binary eval:
  accuracy, MAE, MSE, ROC-AUC, threshold sweep), `generation_1/I5/paths.py`,
  `generation_1/I5/README.md` ("Lancius as rules engine" framing), plus the
  acquisition tools (`tools/acquire_and_train_i5.py`,
  `tools/fire_data_acquire.py`, `tools/make_synthetic_corpus.py`) and the
  checkpoint converter `bin_to_lancius.c`.
- **Infrastructure:** `.gitignore` gains corpus/model/result ignore rules for
  both generations plus `MATH_COMPENDIUM.md` and `I6_TRAINING_STATUS.md` as
  dev-only artifacts; makefile gains `train_i5`/`train_i6` LINK rules and
  registers both in BINS (43 binaries).
- **Documentation:** `README.md` and `generation_1/README.md` span I1-I6 with
  I5 as rules engine and I6 as flagship verifier targeting MAE/MSE < 1e-3;
  the I4/I5 tracks are documented alongside Idea1.

## V1.2RC3.1 (2026-10-24) — shell fixes + model-release lineage (no format break, no ABI change, no numerical behaviour change)

The RC3.x line exists for an explicitly limited purpose: **model, dataset and
fabric iterations**, cut from an unchanged `v12R2` codebase — no format
change, no stable-API change, no numerical change, so no `V1.2RC4` and no
`v12S` scope moves. RC3.1 is the first of them and carries four
composition-layer repairs (none in `src/`) plus the first two model-lineage
assets that postdate RC3 (the I3 verifier and the I4 fire-risk export):

- **The I2 fabric was dead on arrival at any cwd but the repo root.**
  `paths._find_repo()` walked up on a repo-root `lancius` sentinel that the
  build reorganization had removed, fell back to `os.getcwd()`, and `bus.py`
  hardcoded the same removed root layout — so every foreign-cwd verdict died
  on `FileNotFoundError`. I3's fix (`makefile` sentinel + three-candidate
  `find_lancius()` naming everywhere it looked) is backported unchanged.
  Verified: `generation_1/I2/bus/bus.py` runs its dispatch → aggregate round
  trip from `/tmp/opencode` with no overrides.
- **`lancius doctor`/`status`/`train` probed stale root-relative paths** and
  reported `binaries: 0/5 present` against a built tree — the documented
  §18.6.2 defect class, in the operator's first-contact tool, at three call
  sites. `lancius_cli.c` gains `bin_path()` (sibling of the running CLI →
  `./name` → `build/bin/name`; the miss case names where it looked).
  Verified: doctor `OK ×5` and status `5/5` from the repo root and
  `/tmp/opencode`; `train verifier --dry` resolves the `build/bin` sibling.
- **A makefile omission of the same class:** the in-flight `train_i4` edit
  added the `LINK` rule without `BINS` membership, so plain `make` never built
  it — and had never built `train_i3` either. Both registered; plain `make`
  produces 41 binaries now.
- **Documentation drift in the release-adjacent lineage entry point:**
  `generation_1/README.md` still described two generations and a
  "58M-parameter" I1 (the card owns 10,771,461); the I2 `chat.py` docstring
  carried the same 58M; and `MODEL_CARD_I3.md` said "12 clones" where the I3
  README has always said 11 champion clones + 1 diverse sibling (`alu_01`,
  seed 20261021) — confirmed by sha256 across the pool (11 × `0ca8…`,
  `alu_01` = `9222…`). All three corrected beside the originals.
- **I4 entered the tree**: `examples/train_i4.c` (921 lines, the unified
  trainer contract with validation-AP selection and 20× positive
  oversampling), the frozen task spec, the tool pipeline, evidence JSONs and
  the card; the 157MB corpus / 172MB raw data / weight dumps / probability
  dumps are gitignored reproducible outputs, and `i4_mlp.lancius`
  (sha256 `7d7481a0…e3f0ced6`) ships as a release asset.

Gates after the batch: `make check` RC=0 with the edits in tree; -Werror
build clean; `docs/releases/v12R2/GITHUB_RELEASE_V1.2-RC3.1.md` carries the
asset provenance blocks.

## V1.2RC3 (2026-10-19) — training-framework repair: one canonical trainer, the debt of the example driver lineage retired

The framework library (`src/train/lancius_train.c`) grew exact optimizers,
global-norm clipping and a warmup+cosine schedule, but the drivers that actually
trained the verifiers (`train_verifier5.c`, `train_gen1.c`, 731/721-line
copy-forks) predated all of it: each rebuilt its graph from scratch for every
batch, hand-rolled an MSE-on-logits objective with an `lr_eff = LR*NCLASS/2`
step scaling (which normalizes the MSE residual step by rows but does not turn
it into a CE gradient),
shuffled each epoch with a partner-range permutation that is not Fisher-Yates,
printed `-` for the loss it never read, never clipped, never scheduled LR,
selected on overall-exact only, froze `--lancius-rows 256` into every export,
and stored nothing a crashed run could resume from.

`examples/train_verifier.c` supersedes the lineage as a single parameterized
trainer (any FEAT/NCLASS/H1/H2 from `corpus.hdr`):

- the framework's own fused softmax cross-entropy (`lancius_cross_entropy`,
  exact VJP `((sum(y)*softmax)-y)/R`, reducing to `(softmax-y)/R` for
  normalized labels); loss read every step; gradient-checked against
  central differences to <1e-7 at both 512x256 and 4096x2560;
- a persistent training graph — built once, INPUT buffers bound by pointer
  (the autodiff mirror shares `runtime_data`), so a step is one memcpy-into-
  buffers plus one fused fwd+bwd schedule execute, no per-batch graph build,
  no double forward;
- Fisher-Yates epoch shuffle; per-step `lancius_lr_warmup_cosine` (resume
  stretches the schedule over the remaining plan instead of restarting);
- `lancius_clip_global_norm` on every step, fail-loud guards on batch data,
  grads and weights (NaN dies with the index, not two epochs later);
- selection on the deployed metric — mean of val overall- and per-step-exact,
  MAE tiebreak — twice per epoch (`--eval-frac`); checkpoints `best.bin`/
  `last.bin` carry weights, momentum, mu/sd, rng state and step; `--resume`
  continues step numbering and the best-score gate;
- export defaults to `--lancius-rows 1` (row-agnostic deployment; the frozen
  256-row contract was a parent-tracking artifact of the old bus), with
  round-trip verification for any saved batch size;
- loader validates bin file sizes against `corpus.hdr` (emitted by
  `gen_data_gen1.py` alongside the bins; `data_vec/v5/corpus.hdr` added) and
  isfinite-scans features at load — poison rows are rejected with row indices
  before training starts.

`make train_verifier` builds it; `make clean` knows it;
`KNOWN_LIMITATIONS.md` marks the MSE lineage resolved/superseded (the legacy
drivers stay in `examples/` as heritage — the gen-1 artifacts they produced
reference their exact conventions); `tools/prm/sweep_configs.py` now drives
the unified trainer (H1=H swept, H2=64 pinned) instead of a hand-built copy
of `train_verifier5.c`, verified by a 9-configuration wire test (H x 3 seeds,
10 epochs): 9/9 trained, exported and round-trip exact, seed spread
test-exact 0.9970 ± 0.0012 — at width 64 the new objective is no longer
fragile, where the old toolchain saw 48% vs 99% between H=64 and H=96
defaults.

Release: tagged `V1.2-RC3`; notes in
`docs/releases/v12R2/GITHUB_RELEASE_V1.2-RC3.md`; the trained models ship
as GitHub release assets (`*.lancius` stays gitignored, so the release page
is the only place a model binary can be downloaded from).

Smoke results on `data_vec/v5` (20-algo corpus): 512x256 for two epochs
reaches val-exact 1.0000 / per-step 1.0000, held-out overall 0.9981
(n=1574 overall rows, 6764 step rows), export round-trip 3.6e-15 at batch
row-count 1; resume picks up step 111 / best 0.9974 and anneals
`0.0088 -> 0.000524` across the resumed epoch. Full-scale 4096x2560x5ep:
555 steps in ~40 min, val-exact 1.0000 from step 220 on, held-out overall
0.9968 / per-step 0.9999, export round-trip 7.1e-15 at row
count 1; gradients on an objective that actually reads its loss stop
needing the `lr_eff` rescue: the same LR that was tuned around a
double-scaled MSE step anneals monotonically `0.0494 -> 0.0005` with no
divergence events across the run. The legacy `--lancius-rows 256` contract
also round-trips (5.3e-15 at H=128).

## Despot audit V10.3 (2026-10-11) — the default model scored the wrong weights, and the banner could not say so

Two models share `temp/gen1-runs/`: `gen1-lr002.lancius`, built 2026-10-11 by the
corrected `LR=0.002` run, and `gen1-10M.lancius`, built 2026-10-09 by the 2-epoch
run. Both are `65 -> 4096 -> 2560 -> 5`, so the one line `run_big.py` printed
about its model — the architecture — was identical for both, and the script's
default named the older one. Running `python3 generation_1/run_big.py` with no
model argument therefore measured the 2-epoch weights and wrote **overall 0.4474 /
per-step 0.6537** into `results_big/big_summary.txt`, against **0.9356 / 0.8979**
for the corrected model on the identical sweep, master seed 20261007 and the same
92,015 valid rows. A reader comparing the summary against `BIG_SUITE.md` would
find two numbers a factor of two apart and no way to tell which weights produced
either.

- Programming: the banner prints the model's **build date and size** beside its
  architecture, and the model's full identity is written as the first line of
  `big_summary.txt`, so a number can no longer be detached from the weights that
  produced it. Two models of one shape were indistinguishable before, and the
  date is the only field that separates them.
- Programming: the script now **refuses a default that is not the newest
  `.lancius` in its directory**, with the explicit replacement command in the
  message — the failure mode is a default naming a location rather than a model,
  so the location must not be able to silently substitute a different one. An
  explicit path is always honoured (an old model is a legitimate thing to
  compare against); only the *default* is checked, and only against mtime.
- This is the same defect as §18.6.2, in a different directory: `run_tests.py`
  defaulted to a stale `model5.txt` and scored an H=64 network at 48% while the
  H=96 one scored 99%. Two harnesses, two stale defaults, one root cause — a
  path is not a reference to a model.
- Verified: defaults now score 0.9406 at 20 runs/algo and 0.9356 at 1000
  (identical sweep, identical seed — the regenerated summary reproduces the
  earlier run digit for digit); the explicit stale path still runs, at 0.4449,
  and now identifies itself as built 2026-10-09; and the guard was proven by
  pointing a copy of the script at the old default, which refuses and names the
  newest candidate.

## Despot audit V10.2 (2026-10-11) — the sweep was scheduled, not sampled, and the default path scored the wrong network

The `run_big.py` harness ignored its own name in three places. The level was
`LEVELS[k % 5]`, so all 100 algorithms received the same level at the same run
index; the DETAIL walkthrough passed a literal `1.0`, exercising only the
defect-free case; and the `big` tier scaled every parameter by exactly `7`, so
scale invariance was tested at one magnitude and a model that had memorised that
one magnitude looked sane. All three are draws now, still reproducible from the
master seed, with the drawn distributions printed and persisted so the balance
is evidence rather than an assumption.

- Randomization: `--lr` added to `train_gen1.c` (the corrected convention makes
  the shipped `LR=0.05` 1600x hotter and it diverges, so re-tuning needs a flag
  rather than three rebuilds), `BIG_MULTIPLIERS = 2..20` drawn per cell inside
  the retry loop so a retry resamples the scale too, and per-cell levels drawn
  from the master stream ahead of the seeds so the sweep stays a pure function of
  the master seed. A randomization that smuggles in bias is worse than the
  schedule it replaces, so it was checked rather than assumed: across three
  master seeds, cycling and randomized agree within sampling error with both
  signs present (deltas +0.0084, -0.0115, +0.0094 against a paired SE of ~0.011),
  and the set of unbuildable algorithms is identical under both (12/100), with the
  drawn multiplier skipping *less* often than a fixed 7 (178 vs 221 of 12000 cells)
  because a smaller multiplier stays in range more often.
- Math: the defect injector cannot express every level for every derivation, and
  the cells it could not express were entering the tally mislabeled. `+0.5` needs
  a working step that is not the final one and `0.0` needs a suffix to omit, so a
  single canonical step has neither: drawing `+0.5` corrupts the only step — the
  final answer, indistinguishable from `-0.5` — and drawing `0.0` omits nothing,
  indistinguishable from `+1.0`. Eight algorithms are single-step for every draw
  (`cross_2d`, `hadamard_trace`, `diag_trace`, `euler_phi`, `legendre_euler`,
  `divisor_count`, `fermat_little`, `wilson_check`) and three more sometimes;
  over 1500 cells that is **3.5% of the sweep carrying a label its own
  measurements could not support**, capping the accuracy *any* verifier could
  reach at 0.9647 by harness rather than by model. `level_realized()` re-derives
  the intended level from the produced values by exact Fraction comparison and
  drops the mismatches, counting them as `dropped unrealizable levels`. This is
  the same failure mode as the 2-step OOD hole BIG_SUITE recorded, one step worse
  in degree: a 2-step derivation is out of distribution but honestly labelled.
- Math: two fixed pools widened in `tools/prm/verifier5.py` — `_bump`'s four-constant
  pool for the `x == 0` case, and the fatal branch's fixed `{+3, -3, +7}` on every
  structure key. A model could learn "structure wrong means the parameters moved
  by 3, 7 or -3" and a sweep could not distinguish that from "structure wrong
  means the parameters moved". Both now draw a signed offset within a stated
  band, floors and ceilings preserved. `verifier5.py` is shared with
  `run_tests.py`, `report_steps.py` and `bench_gen1.py`, so those numbers move;
  the injector's contract is re-verified on 1200 cells across all 100 algorithms
  rather than asserted.
- Operational: `.gitignore` excluded `generation_1/` wholesale to keep the 266MB
  weight dump out of history, which also excluded the Python harnesses generating
  and scoring it — `run_big.py`, `run_tests_gen1.py`, `algos_gen1_ext.py`,
  `algos_gen1_big.py`, `gen_data_gen1.py`, `MODEL_CARD_GEN1.md` and
  `bench_gen1.py` were absent from every commit while the dump was the entire
  reason the rule existed. The audit trail for a harness disappeared along with
  its scratch space; the rule now names the artefacts and leaves the source.
- Measurement: `tools/prm/run_tests.py` defaulted to `data_vec/v5/model5.txt`,
  which held an **H=64** model predating the H=96 architecture the docs describe,
  so the default scored a different network than the one it documents — 965/2000
  (48.25%). Pointing at the current model gives 1998/2000 (99.90%); retraining
  into the canonical path gives the 1980/2000 (99.00%) and 8301/8351 (99.40%) the
  default now yields. A path can outlive every model ever written into it, and the
  thing being measured quietly changes.
- Measurement: retraction. BIG_SUITE recorded "2-step derivations are OOD for the
  whole stack" — clean-`+1` recall 0.000 (0/60) on `shadow_rates`,
  `lhopital_poly` and `monotonic_quad`, all 2-step algorithms in a corpus whose
  minimum is 3, with the fix said to belong in the corpus. The premise was right
  and the conclusion wrong: under the corrected model all three score **1.0000**
  on 1000 runs each, as does `taylor_linear`, also 2 steps. 0.000 recall was what
  undertraining looks like, not what a distribution hole looks like, and the
  step-size fix — not a corpus change — moved them from 0.020–0.054 to 1.0000.
- Measurement: the fully randomized suite on the corrected model
  (`temp/gen1-runs/gen1-lr002.lancius`, exported by the trainer itself) gives
  **overall exact 0.9356** (86,087/92,015) and **per-step 0.8979**
  (258,084/287,446) over 92,015 valid rows, against 0.4575 / 0.6750 for the
  2-epoch v1 model on the same suite. Levels `-1 0.9138 / -0.5 0.8660 / 0 0.9969
  / +0.5 0.9231 / +1 0.9850`; tiers base 0.9502 / big 0.9218 / neg 0.9342.
  Drawing the scale multiplier makes the `big` tier trail `base` by 2.8 points,
  which the pinned `x7` sweep reported as flat — a measurement that was an
  artifact of the single magnification it tested. What is weak now
  (`sum_odd 0.6657`, `partial_fractions 0.6680`, `inverse_2x2 0.6970`) is not
  separated by step count: `inverse_2x2` has 3 steps, well inside the training
  range, and two of the weak have the same count as three now scoring 1.0000.

Not done: `run_tests.py:284` and `run_tests_gen1.py:108` still select levels by
`% len(LEVELS)`. Same cycling schedule removed here, deliberately not changed,
because the request named `run_big.py` and because changing them invalidates
figures in three documents at once — the numbers move and the new ones have not
been baselined.

## Despot audit V10.1 (2026-10-11) — why the model accuracies were low

**Math correction (2026-11-23):** the original account below incorrectly
described a scaled MSE residual step as if its gradient were equivalent to
cross-entropy. For mean-element MSE the logit gradient is
`2*(z-T)/(rows*NCLASS)`; for mean-row softmax CE it is
`((sum(T)*softmax(z))-T)/rows`, reducing to `(softmax(z)-T)/rows` for
one-hot targets. No constant converts the two. Multiplying the MSE update rate
by `NCLASS/2` only changes its scale to `1/rows`; it remains an MSE update.
The PRM framework trainer now optimizes CE directly. The older Gen1/I3
trainers retain MSE as their stated objective. Historical C-trainer kappa
values are also withdrawn: their confusion-matrix calculation used predicted
class counts for both marginals. The source formula is corrected; values need
recomputation before reuse.

Every `examples/` trainer was run to completion and its reported accuracy
traced to a cause. Three causes, one of them a genuine defect that the V10
audit had *documented in prose and then left in the code*.

- Math/Programming: the trainers' step size divided by `pe` twice
  (`examples/train_prm_verifier.c`, `train_verifier5.c`, `train_gen1.c`; each
  built a graph of `mean((logits-onehot)^2)` whose VJP is already `(2/pe)*(z-T)`
  and then stepped with `lr_eff = LR*2/pe`, so the effective step scaled as
  **1/rows^2**). The in-code comment justified this by asserting softmax CE
  gives `dCE/dz = (1/rows)*(z-T)` — false; the truth is
  `(1/rows)*(softmax(z)-T)`, and the two differ by the softmax Jacobian, which
  is input-dependent, so no constant converts one gradient into the other.
  Corrected to `lr_eff = LR*NCLASS/2`, the MSE update is scaled to
  `LR*(1/rows)*sum_r(z_r-T_r)*x_r`; this remains an MSE-residual update. The
  shipped factor had no closed-form equivalent; at rows=1024 it was 2304x too
  small. Behavioural proof, 25 epochs, same data, same LR:
  batch 64/256/1024 = 0.4913/0.4821/**0.3306** before, **0.5055/0.5030/0.5155**
  after. The 0.3306 is chance and *below* the 0.4418 majority baseline, because
  the step had shrunk to 2.1e-8 per parameter per step. At batch 64 the fix is
  worth only ~2 points (0.4957 → 0.5104), since the representation is the
  binding constraint there — see the ceiling result below. `tools/prm/ref_prm.c`
  updated in lockstep: its `LR*(2/pe)*(2/NCLASS)` was a *faithful* mirror of the
  buggy step, which is why its 0.4959 tracking the framework's 0.4957 to four
  decimals was evidence of a shared defect, not of correctness. Those are
  historical results; current PRM CE results have not been rerun.
- Measurement: the PRM 3-class accuracy is a **feature ceiling, not a training
  failure**. A tuned linear softmax classifier on the same 16 byte-level
  features reaches **test acc 0.4870, CE 0.9972**; the nonlinear Lancius model
  reaches 0.5104 (0.4957 before the step fix). Both sit at the ~0.49 the
  representation permits, against a 0.4418 majority baseline. This is the
  quantitative form of the minimal-pair proof already in §18.4: 1150 pairs with
  bit-identical features receive bit-identical predictions, so the capability is
  absent from the featurizer. Separately, minimising mean-MSE-on-logits caps the
  achievable CE at `ln(1+(C-1)/e)` ≈ 0.555 for C=3, because the MSE optimum is a
  hard one-hot logit vector rather than a calibrated distribution — which is
  why Lancius reports CE 1.0395 against the linear model's 0.9972 despite the
  higher accuracy.
- Measurement: Gen1's published **0.5871 was an undertraining artifact**. The
  model card recorded a 2-epoch, batch-512 run — about 192 optimiser steps for
  10.77M parameters, i.e. the class prior plus a bias term. Three compounding
  causes, all now measured and fixed: (a) step count — the same code at 5 epochs
  reaches **0.8960** (the shipped, buggy step) and then
- Measurement: with the corrected step, Gen1 reaches **test overall exact
  0.9903** (2344/2366), per-step **0.9980** (9903/9921), macro-F1 0.9903/0.9948
  (recomputed), MAE 0.0082/0.0017, κ 0.9878/0.9970, on the same 5 epochs at
  `LR=0.002` / batch 256 / seed 20261007, epoch 4 selected on validation
  (val exact 0.9935). Curve `0.9791 / 0.9856 / 0.9914 / 0.9935 / 0.9899`.
  Every algorithm at or near 1.0 except `factorial_recurrence 0.9224` and
  `fibonacci_iter 0.9790`. The shipped `LR=0.05` diverges under the corrected
  convention (it becomes 1600x hotter), so a re-tune was required — the
  1-epoch batch-1024 sweep brackets it: LR 0.0005 → val 0.8676/0.1320,
  **0.002 → 0.9489/0.0457**, 0.01 → 0.1014 (collapsed).
  A naive LR search on the shipped convention could not have found this,
  because `2/pe` hid the batch size inside the objective.
- Documentation: per-class breakdown of the Gen1 error replaces the old
  `-0.5 -> +1` claim, which the confusion matrix does not support at depth.
  The dominant bucket is **`+0.5 -> +1` at 84/476** — "mostly true, something
  wrong" certified as "plain true" — with the cross-sign leaks (`-1 -> +0.5` 18,
  `-0.5 -> +1` 18, `+1 -> -0.5` 33) a small fraction of total error but the only
  ones that matter for a verifier.
- Math: **macro-F1 was miscomputed, and only in some trainers.** The
  `for (int r...; r != c) fp += cm[r][c]; fn += cm[c][r];` single statement
  guards `fp` with its `if` but not `fn`, so `fn` swallowed the diagonal and
  recall became `tp/(tp + rowsum)`. On a near-perfect model that is
  `recall = 0.5000` in every class, and macro-F1 reads ~0.667 where the printed
  confusion matrix implies ~0.997. Present in `train_verifier5.c`,
  `train_gen1.c` and `tools/prm/ref_prm.c`; **absent** from
  `train_prm_verifier.c:85`, which braces the `if` correctly. Caught by
  recomputing the matrix the same run printed: verifier5's `0.6385` is
  **0.9971**, Gen1's `0.6172` is **0.8941**. Accuracy and MAE were not
  affected by that macro-F1 defect; the separate kappa marginal bug is noted
  above, so those kappa values are withdrawn. The published
  "verifiers have low macro-F1" reading was an artifact of the metric, not of
  the models.
- Operational: `--lr` added to `train_gen1.c` so the corrected convention can be
  re-tuned without a rebuild. Also recorded: `fwd_logits` is cache-hostile
  (`W2` is 84 MB streamed with stride `H2` per row), so the held-out pass costs
  ~1 TB of memory traffic per call and the trainer spends ~15 minutes
  *evaluating* after the last epoch on an 18-core box — the reason earlier
  truncated runs looked like they had stalled at the final epoch when they were
  in fact still computing.

## Despot audit V10 (2026-10-11) — the substrate measured against a source that never executes Lancius

V9 proved the library against NumPy and torch, which is still a comparison
between two floating-point programs that can share a wrong assumption about
what the hardware and the C library do. V10 adds `make check-physics`, whose
second arm cannot be wrong in the same way as the first: a C probe compiled
with the project's own flags records what this machine actually produces, and
`physics_oracle.py` re-derives every number from IEEE 754-2019 bit patterns,
ISO/IEC 60929 decimal arithmetic (`decimal.exp/ln/sqrt` are correctly rounded
by specification), Machin's π feeding a Taylor erf, `zlib.crc32` / IEEE 802.3
and the source papers — an engine that never imports or executes Lancius and
needs no torch. 56 checks, 0 failures, python3 stdlib only. Re-proven by
`make clean && make -j && make check` plus the full suite (oracle 284/284
with torch present, physics 56/56).

- Math: `kernel_matmul_f32` rewritten as IKJ over a register-blocked column
  tile (`src/math/lancius_kernels.c:891`, was `(r,c,k)` walking `b` as
  `b[k*N+c]` with `c` inner — strided, unvectorised, and a double accumulator
  round-tripping through memory, which is why FP32 measured **3.6 GFLOP/s
  against FP64's 12**, slower in a wider type). The FP64 accumulator and the
  single final rounding to float are the convention the external oracle pins
  and are unchanged; the ascending k-order is unchanged, so every output bit
  is identical — proven by dumping 12 shapes before and after (including the
  non-multiples-of-8 `17x19x23` and `65x67x71` that would catch a tile-boundary
  bug) and diffing, then re-proven by the unchanged 46/46 kernel oracle.
  **3.6 → 11.4 GFLOP/s** at 512³.
- Programming: pool oversubscription fixed
  (`src/runtime/lancius_threadpool.c:36`, was every pthread worker opening a
  full OpenMP team — 4 workers × 18 threads = 72 OS threads for one matmul
  node, with wave parallelism stacked on kernel parallelism instead of
  replacing it; measured by the probe's sampler at 22–23 OS threads mid-run).
  Each worker now pins its team to 1, which sets only the calling thread's
  nthreads-var so the serial path keeps the full team; after: delta = 1. Pool
  execution is consequently bit-deterministic, because no kernel on a worker
  can vary its reduction partition with the machine's CPU count. Budget pinned
  by the gate (`delta ≤ pool + 2`).
- Operational: `tools/audit/mutation_test.sh` now `trap`s EXIT/INT/TERM/HUP
  and restores the original (`ACTIVE_MUT_BAK`), because a killed run left the
  injected defect in the tree — this pass lost time to an INT8 `int64_t sum` →
  `int32_t sum` still sitting in `lancius_kernels.c`; a gate that can leave the
  tree *more wrong* than it found it is a hazard. `make clean` gains
  `audit_v7_hardening` (was missing, so clean left a gate binary behind) and
  the new artefacts. `generation_1/` (541 MB of PRM scratch incl. a 266 MB
  weight dump) gitignored before it could reach history.
- New gates: `make check-physics` (56 checks: DBL_EPSILON/subnormal/ties-to-even
  anchors; libm exp/tanh/sin/cos/log/sqrt ≤ 0.49 ulp and erf ≤ 0.22 ulp vs the
  decimal reference; GELU max deviation **4.73236e-04 at |x|=2.6989** recomputed
  from both published formulas and pinned to the comment's 4.74e-04;
  `sqrt(2/pi)` literal 0.449 ulp; attention `1/sqrt(d)` and RoPE `θ^(-2i/d)`
  from Vaswani/Su; FMA contraction **0** under our own flags, so the repo's
  bit-identity claims do not secretly depend on a compiler switch; matmul
  bit-identical at 1 vs 8 threads and serial vs pool; v2 CRC byte-identical to
  `zlib.crc32` with `"123456789"` → `0xCBF43926` confirming the reference);
  wired into the makefile and CI (six gates per push, not the four the README
  claimed — that sentence was already stale). Softmax backward hole closed:
  `graph_oracle_dump.c` dumps dy/y/dx for ordinary and saturated rows and
  `graph_oracle.py` pins `dx = y*(dy - Σ dy·y)` by torch autograd plus the two
  structural properties a wrong axis or missing `dot` breaks; graph oracle
  37 → 45, total 276 → 284, 0 skipped.
- New measurement: `make bench_kernels` (`examples/bench_kernels.c`), median of
  7 after a warm-up that absorbs first-touch and libgomp team creation, FLOP
  formula and thread environment printed beside every rate, deliberately not a
  gate member because timing must never fail the suite. On the audit box:
  matmul fp64 13.7/10.5/12.7 GFLOP/s at 256³/512³/1024³, gelu 159 Melem/s,
  layernorm 890 Melem/s, causal attention 9.2 GFLOP/s at S=256 H=8 D=64, and
  the honest pair — graph e2e serial 10.8 GFLOP/s vs pool=4 at 3.0, because a
  single node has no wave parallelism to exploit and the pool is then pure
  overhead. `KNOWN_LIMITATIONS`' "nothing measures throughput" is retired and
  replaced by what is still unchecked (model-scale training throughput, any
  cross-framework comparison).

## Despot audit V9 (2026-10-09) — math, programming, operational truth

Hostile formula-by-formula, line-by-line audit of the entire system plus
independent re-execution against NumPy 2.5.1 / PyTorch 2.13 CPU / closed form.
13 confirmed defects, all fixed and re-proven by `make clean && make -j && make check`
(RC=0) + `tools/audit/oracle_gate.sh` green (46/46 kernels, 37/37 graph,
169/169 train-lib, 11/11 conv2d-vs-torch, 13/13 reductions+softmax-vs-torch,
276 total, 0 skipped with torch present) + targeted reproducers in
`temp/despot-v9/` (CE-NaN, pool-NULL, VM-bounds, VM-HALT).

- Math: `CROSS_ENTROPY` fwd now rejects NaN/Inf/negative targets with
  `NUMERICAL` (`src/runtime/lancius_scheduler.c`, was `if (yc>0)` skip that
  silently disagreed with its own BWD which differentiates y raw: fwd finite
  err 0 + bwd NaN on `[NaN,1]`); INT8 matmul validates `scale_b>0` finite
  (`was silent NaN out err 0`, now `NUMERICAL` like INT8 conv in
  `lancius_vision_ops.c:55`). Valid one-hot/soft targets agree with torch
  to 1e-15; `yc==0` stays skipped (0*log p == 0).
- Programming: v2 save no longer silently downgrades to v1 on refusal
  (`src/core/lancius_serialize.c:61`, was per-channel/ bad-dtype -> magic
  `0x21434E41` v1 with lost scales + stale err + rc 0; now preserves v2 error
  and returns -1; legacy v1 body kept as explicit
  `lancius_graph_save_v1_legacy` opt-in); v1 load frees truncated payloads
  before fail (was leak per short-read, buffers not yet bound OWNED) and sets
  `LIMIT` on absurd elems (was NULL + err OK); stable handles carry a
  per-process 64-bit secret cookie + owner graph (`src/core/lancius_stable_api.c`,
  was magic-constants-only forgery with stack struct passing `destroy/compile/read`
  + cross-graph reuse unchecked; now `INVALID_HANDLE` without 64-bit guess);
  `lancius_pool_submit` sets `NULL_PTR` (was silent return vs `pool_wait`
  loud); VM gains `lancius_vm_execute_checked` with `out_len_elems`
  (`include/lancius/lancius_bytecode.h`, was unbounded `memcpy` heap overflow
  on short `out`; `train_mnist.c` migrated; legacy wrapper delegates with
  `SIZE_MAX`); memory planner tears down and returns NULL on any error
  (was `set_error+continue` then return partial plan poisoning later aborts);
  Python TOCTOU closed (`onnx_to_lancius.py`, `export_lancius_onnx.py`: open
  + `fstat` + capped read, was stat-then-reopen unbounded); `manage_datasets.py`
  caps inflate at 8GB + tar members at 8GB total (was capped 2GB compressed
  then unbounded `copyfileobj`/`extractall` disk-fill); CLI `--topk` capped
  at 100 + display scans at most 100k cols (was 1..1M with `O(topk*C)` hang
  on `wide.lancius --topk 1000000`).
- New find while proving the VM fix: trailing `HALT` falsely failed
  (`src/compiler/lancius_bytecode.c:159`, V6 guard required 3 words before
  reading op so `code_len=5` ADD program with `HALT` at pc=4 hit `4+3>5`
  -> `GRAPH_INVALID` on a valid program; `make check` never exercised the VM
  path since `train_mnist` is manual-only). Guard now requires 1 word for op,
  then per-op need. Proven: 2x2 ADD `out=[2,3,4,5]` exact, short `out[1]`
  -> `LIMIT -22`, full `out[4]` -> 0.
- Operational: `SAN_AUDITS` gains `test_diamond_memory` + `train_verifier_head`
  (was 26 omitting 2 gate members; `distill` standalone documented);
  `ubstrict_sweep.sh` gains `fuzz_lancius/test_path_bg/diamond` (was 25 with
  holes); `.gitignore` + `make clean` gain `trainlib_dump` (was `??`
  untracked + stale after clean); `oracle_gate.sh` counts `^  SKIP` and fails
  when torch present but skips >0 (was matching substring `skipped` so
  `0 skipped` summary falsely failed; now 276/276 0 skipped green); `sanitizer_sweep.sh`
  header corrected (was claiming 3-binary uninstrumented gate, true pre-V7);
  docs reconciled: `audit_v7_hardening` 346 checks (was 1226 in 3 files, 3.5x
  overstatement), mutation 18 caught + 1 neutral = 19 tries (README dropped
  denominator), kernel 46/46 (was 41/41 stale), requirements gain
  torch + libcurl/zlib, install/ABI scope clarified, version mapping
  `1.2.0` == `V1.2RC2` dev stated.
- Proven: `make check` RC=0 from clean tree; oracle 276/276 0 skipped;
  reproducers `repro_ce_nan` (`NUMERICAL -21`), `repro_pool` (`NULL_PTR -2`),
  `repro_vm` (`LIMIT -22` short / exact full) all RC=0 in `temp/despot-v9/`.

## V8 truth batch: every constant and equation checked against its primary source

Finite differences prove the derivative of whatever function was implemented.
They do not prove the intended function was implemented — a wrong constant is
perfectly self-consistent and passes every internal test, which is exactly the
failure mode V7's external-oracle gate cannot see. So every constant, equation
and dataset fact was checked against the source that defines it. Full table with
the published equation beside the computed one:
`docs/DESPOT_TRUTH_V2.md` §17.

**One real error, found and fixed.** The GELU comment in `lancius_kernels.c`
claimed max deviation from erf-exact GELU of `~2e-3`. Measured over a dense scan
of `[-12,12]` the true maximum is **4.74e-04** at x = 2.699 (rms 1.42e-04), so
the claim overstated the error fourfold — and worse, the external oracle had
inherited that same unverified figure as its own acceptance bound, so the oracle
was rubber-stamping the comment instead of checking it. The comment is corrected
and `kernel_oracle.py` now measures the deviation and pins both the maximum and
the rms, which is the difference between a bound that is checked and a bound
that is assumed.

**Verified exact against the primary source:**

- **GELU** `0.5x(1+tanh(sqrt(2/pi)(x+0.044715x^3)))` — Hendrycks & Gimpel 2016
- **LayerNorm** biased `1/n` variance, eps inside the sqrt, default 1e-5 — Ba,
  Kiros & Hinton 2016; agrees with `torch.nn.functional.layer_norm` to 6.7e-16
- **RMSNorm** `a_i/RMS(a)*g_i`, mean statistic deliberately removed — Zhang &
  Sennrich 2019 eq. 4
- **Attention** `softmax(QK^T/sqrt(d_k))V` — Vaswani et al. 2017 eq. 1
- **RoPE** `theta_i = 10000^(-2(i-1)/d)` — Su et al. 2021 §3.2.2; the code's
  element index equals `2*(pair index)` so the schedules are identical, and the
  defining relative-position property was verified numerically (4.4e-16)
- **SiLU / SwiGLU** `silu(gate)*up` with three numerically stable branches —
  Hendrycks & Gimpel, Ramachandran et al. 2017, Shazeer 2020
- **AdamW** `theta_t = (1-lr*lambda)theta_{t-1} - lr*g~` — Loshchilov & Hutter
  2019 eq. 2; epsilon outside the sqrt as PyTorch does; 5.6e-16 from
  `torch.optim.AdamW` over 20 steps
- **Cosine schedule** — SGDR eq. 6, endpoints exact
- **Gradient clipping** `if ||g|| >= t: g *= t/||g||` — Pascanu et al. 2013
  Algorithm 1; `>` vs `>=` differs only at exact equality where the scale is 1.0
- **GQA** `hk = hq / (n_heads_q/n_heads_kv)` — Ainslie et al. 2023 §2.2
- **He init** `std = sqrt(2/fan_in)`, conv `fan_in = C_in*K_h*K_w` — He et al.
  2015 §2.2
- **INT32 accumulation** the in-comment threshold "132104 terms" verified
  exactly: int8 spans [-128,127] so max |product| = 16256, and
  `2147483647/16256 = 132104.06`. The code's `int64_t` is stricter than the
  ONNX `ConvInteger` spec, which requires int32
- **CRC-32** byte-identical to `zlib.crc32` on both real model files
  (0xde62d723, 0x3084e45b)
- **Online softmax** the `exp(m_old-m_new)` rescaling is exact, not approximate:
  numerically identical to direct softmax to 2.2e-16, and causal row 0 provably
  attends only to itself
- **MNIST / CIFAR-10** verified by content invariants because a `.tar.gz`
  digest is not comparable across mirrors: IDX magic 2051/2049, 60000/10000
  records, 28x28, and the published class balances — CIFAR-10's test split is
  exactly 1000 per class, MNIST's train balance matches to the digit

**One divergence recorded rather than changed.** The INT8 quantizer clamps to
`[-128,127]`; the TFLite spec and TensorRT both specify `[-127,127]`. The clamp
is numerically inert because `scale = max_abs/127` makes -128 unreachable — the
H5 oracle asserts `±127` are both reached and `-128` never is — but the reason
is recorded in §17.2 so that a future code path which *could* produce -128 knows
the clamp has to change first.

**And two self-corrections worth recording, because both were my error rather
than the code's:** comparing the CIFAR *binary* tarball against the published
MD5 of the CIFAR *python* tarball, which are different files, and testing the
online-softmax causal mask as `j > last_row` instead of `j > i`. In both cases
the artefact was wrong and the implementation was right; the oracle gate had
already caught the real behaviour independently.


## V7 truth batch — the gate audited against itself, and four defects it found

The external-oracle discipline has a standing weakness: the oracle is written
by the same person who wrote the code, so it can share their blind spot. This
batch adds two gates that do not ask the author to be right, and they found
four real defects — including one where a headline documented feature could not
run at all.

### Defects found and fixed

- **`SUM_AXIS_ND` fell through to the vision router and poisoned the error
  channel.** The branch computed correct values, had no terminating `return`,
  so control reached `if (n->op >= LANCIUS_OP_CONV2D)` and
  `lancius_execute_vision_op` rejected opcode 42 with `UNSUPPORTED_OP`. The op
  produced the right answer and then set a sticky failure that
  `lancius_ir_autodiff` reads as "abort the whole training graph" — so any
  downstream error check in the same thread inherited a false failure. Found by
  driving the op through the public API and asserting the post-execution error
  state, which no existing audit did.
- **45 autodiff abort paths leaked `tg->grad_nodes`.** `lancius_ir_autodiff`
  allocates it once; 45 failure branches freed `grad_map` and `fwd_to_full` and
  then called `lancius_graph_destroy(tg->graph); free(tg);` without it. ASan:
  `Direct leak of 40000 byte(s) in 1000 object(s)` at
  `lancius_autodiff.c:186` — and `audit_fault_injection`, a standing gate
  member, leaked 72 bytes on every run, exiting ASan-clean-tree red. Every
  abort now routes through one `autodiff_abort()` helper, so the next op cannot
  reintroduce the leak: the compiler sees one free per allocation.
- **`lancius_broadcast_to_shape` was stricter than the operation it builds.**
  Its 4-D sibling `lancius_broadcast_4d` and the BROADCAST executor both
  accept trailing-rank alignment with per-dim `da == 1 || da == out[i]`;
  `broadcast_to_shape` demanded exact shape equality for every non-scalar. Two
  consequences, both real: the documented `SUM_AXIS_ND` VJP
  (`dx = broadcast_to_shape(dy)`, where `dy` is `[R,1]` and `x` is `[R,C]`)
  **could never build**, so every training graph containing a `SUM_AXIS_ND`
  forward node aborted with `INTERNAL` — R3-1's headline feature was not
  trainable end to end; and 1-D and 3-D expanding broadcasts were unbuildable
  while their 2-D and 4-D equivalents worked, so the v2 loader's `ndim >= 1`
  branch could only ever see exact-match shapes. Fixed to the NumPy rule;
  `SUM_AXIS_ND` gradients are now exact against central differences at ~1e-9
  on both axes.
- **Two gate members leaked their own buffers.** `test_path_bg` leaked 960
  bytes per run and `audit_modern_llm` 640+ bytes, both by assigning
  `node->runtime_data` directly rather than binding ownership, so
  `lancius_graph_destroy` correctly refused to free memory it did not own.
  Fixed with `lancius_node_bind_owned_heap` and an explicit release.

### New gates

- **`make check-oracle`** — every kernel and every graph-level op recomputed
  from a source that does not link or import Lancius: NumPy, torch autograd,
  hand-derived closed form, and central differences on the definition of the
  forward op. **41/41** kernel checks, **37/37** graph-level checks, covering
  matmul/FP32-matmul, conv2d at two stride/pad settings, INT8 conv, LayerNorm
  and RMSNorm forward + all three backwards, GELU forward + backward,
  SwiGLU, RoPE, causal attention, GQA (group mapping forced by construction),
  KV-cache (and its equality with the last causal row of full attention), SGD /
  SGDM / AdamW (against `torch.optim.AdamW`), global-norm clip, both LR
  schedules, softmax (sum-to-one and shift-invariance), cross-entropy, MSE,
  N-dim broadcast at 2/3/4-D, `SUM_AXIS_ND` on every axis, conv dgrad/dw by
  central differences, maxpool forward + argmax-routed backward, fused
  conv+relu bit-identity, and a whole MLP against torch autograd.
- **`make check-mutation`** — injects real defects into a pristine tree and
  requires the gate to go red. **First run: 8 caught, 7 survived.** Those 7
  were holes in the gate; each became a check in the new
  `examples/audit_v7_hardening.c`. **Second run: 18/18 caught, 1 verified
  behaviourally neutral, 0 holes.** The neutral mutation (arena size rounding
  32B -> 8B) was proven equivalent rather than assumed: `ALIGN_UP(ptr, 32)`
  already separates consecutive allocations, and 4096 allocations of varying
  sizes cross no 32-byte boundary under either rounding.
- **`make check-sanitizers` rewritten.** It used to rebuild three binaries
  against a `liblancius.a` that was **not instrumented**, so nothing inside the
  library was ever checked, and 25 of the 28 audits never ran under a
  sanitizer at all. It now instruments the library and every audit and runs all
  of them under ASan + UBSan + LeakSanitizer: **26/26 clean**.
- **`make check-ubstrict`** — UBSan alone with `-fno-sanitize-recover=all`, for
  the checks that only exist outside the combined mode (signed-integer-overflow,
  shift, bool, enum, float-cast-overflow, integer-divide-by-zero, object-size,
  bounds): **25/25 clean**.
- **`examples/audit_v7_hardening.c`** — 1226 checks (H1-H9): the sticky-error
  contract per op, softmax/CE/attention stability at |z| up to 1e5, arena 32B
  alignment across 64 fresh arenas, the alignment cap, quantizer scale
  exactness and round-trip bound, the fusion shape guard, a representative op
  table, the `broadcast_to_shape` contract at every rank with a v2 round-trip,
  and INT8 64-bit accumulation proven at 204800 taps (past the 132104-term
  int32 threshold).
- **`.github/workflows/gate.yml`** — the gates ran only when a human typed them.
  Every gate now runs on every push and every pull request, with logs uploaded
  as artifacts.

### Documentation reconciled

`SUM_AXIS_ND` was still described as deferred and "currently fails loud" in
`README.md`, `MANIFEST.md`, `KNOWN_LIMITATIONS.md`, `docs/ARCHITECTURE.md` and
`docs/DESPOT_TRUTH_V2.md`, five documents contradicting `docs/v12R2_SCOPE.md`
and the code — including the README contradicting its own feature table 240
lines apart. All reconciled; the historical v12R1 release notes and the v12R1
CHANGELOG entry keep their own framing, which is correct.

`CONTRIBUTING.md` described a style the code does not use in any respect
(`int *ptr` vs the uniformly-actual `(double*)`, a 100-column limit that 1,287
source lines exceed, `//` for single-line comments vs the uniformly-actual
`/* */`). A `.clang-format` now encodes the style the code actually follows and
the document describes it accurately.


## Stress runner debug mode

`run_stress.sh` gained a debug mode: it rebuilds the stress binaries into
`build-debug/` with sanitizers so the release build and `liblancius.a` are
never clobbered (unlike `make test_asan`, which rebuilds those same names in
place). It defaults to `-O0` because, measured with gcc+ASan here, both a
heap-buffer-overflow and a leak are caught at `-O0` and both go UNDETECTED at
`-O1` — the optimiser elides or vectorises the operations the sanitizer
instruments, so a green `-O1` run is confident and blind. UBSan is built with
`-fno-sanitize-recover=all` and run with `halt_on_error=1`, because plain
UBSan only prints and continues and would turn undefined behaviour into a
silent pass.


## R3 training-wrap (in progress) — actual framework that safely trains

v12R2 proves Lancius can learn; this batch closes the remaining
fail-loud holes so MLP/CNN/norm graphs train end-to-end with proofs:

- R2-7: `LANCIUS_OP_SUM_AXIS_ND` (id 42) end-to-end — builder, checked
  row-major executor (ahead of the vision router), v2 persistence (axis in
  axes[0]), forward clone, VJP via broadcast-back, general N-dim partial
  reduction in `accum_grad` plus the BROADCAST VJP (2D/4D proven paths
  kept). 3D `[2,1,4]+[2,3,4]` trains (was fail-loud) with exact grads;
  `audit_sum_axis_nd` 21/21 in `make check` (values 1..4-D, 2D
  equivalence, bad-axis reject, roundtrip, 3D exact, finite-diff 4.1e-12).
- R2-8: batched transpose (id 43, forward + persistable) unlocks
  `MATMUL_BATCHED` backward (`dA=dY@Bt, dB=At@dY`, finite-diff ~1e-10);
  dedicated `LAYERNORM_BWD[_GAMMA,_BETA]` (44..46), `RMSNORM_BWD[_GAMMA]`
  (47..48), `GELU_BWD` (49) kernels + pre-router executors + builders +
  VJPs incl. gamma/beta grads (finite-diff ~1e-9..1e-11); fault gate now
  asserts bmm success + GQA still fail-loud; `audit_train_bwd` 24/24.
  Attention/GQA/SwiGLU/RoPE backward stays fail-loud by staged scope.
- R2-9: `lancius_clip_global_norm` multi-tensor clip (+ audit proofs);
  `audit_train_converge` 12/12: 2-4-1 tanh XOR via graph+autodiff+SGD
  solves 4/4 in 28ms, same-seed rerun agrees 1e-12, v2 checkpoint at
  half-time resumes to the same loss 1e-9. Optimizer moments stay
  caller-owned (stateless lib contract); weights checkpoint via v2.
- No format break (ids appended; old files load identically), no
  stable-ABI break (additive builders + widened success surface).


## despot audit V8 (2026-10-03) — external-truth re-audit

Same audit as V7, re-proven against live external sources (not repo lore):
NumPy/PyTorch oracles, ONNX spec, C11/POSIX/OpenMP/CMake/Python docs,
plus independent re-execution of every AI-output claim. 8 confirmed
defects, all fixed and re-proven by `make clean && make -j && make check`
+ `check-sanitizers` + `audit_pytorch_parity.py` green (`3.42e-07`).

- Math: `conv2d_bwd` builder + executor verify grad `[N,C_out,eH,eW]`
  incl. grad-C vs weight-C_out (was silent wrong-channel + OOB; V7 had
  closed bwd_w/maxpool_bwd, this hole remained).
- Programming: stable tensor handles are magic-tagged wrappers borrowed
  from their graph (were raw `node*`, any forged pointer derefed);
  wrong-type/stale wrappers return `INVALID_HANDLE`; graph destroy
  invalidates + frees all wrappers. ONNX Reshape honors `allowzero`
  (explicit-0 raises; 0+-1 mix raises). `export_lancius_onnx.py`
  layout guard is `raise ValueError` (was `assert`, stripped under -O).
  Makefile sets `.DEFAULT_GOAL := all` with depfiles trailed last (bare
  `make` built only `arena.o` after any clean build — incremental builds
  were silently stale for all later edits).
- Converter truth (parity was RED): Reshape shape tensors no longer
  emitted as 1D INPUTs (loader rejects 1D by design); Reshape carries
  data-input only; Relu/Add/Flatten/MatMul ndim follows data rank (2D
  RELU was emitted 4D). Fresh LeNet converts 21 nodes (was 22 with
  helper), loads OK, parity `3.42e-07` bit-for-bit the documented value.
  `parity_runner` + `lancius info` print `(err=N: string)` on reject.
- AI outputs: `train_micromodel` is feat-agnostic (`feat=xn/tn`, any
  1..64; 16-dim distill bins load `32 rows x 16`, loss falls; rejections
  say shape-rejected vs not-found honestly); synthetic stays 8-dim with
  `0.291094->0.000010` endpoints. `eval_verifier` De Morgan is a real
  check (`max(-a,-b)` independently + distinct-input case).
- Proven: `make check` green from clean tree; `check-sanitizers` green;
  parity `3.42e-07`; micromodel synthetic + 16-dim both fall;
  `allowzero=1` + `0+-1` both raise; no `assert` in exporter/bridge/
  converter guards.


## despot audit V7 (2026-10-03) — math, programming, operational truth

Hostile formula-by-formula, line-by-line audit of the entire system.
17 confirmed defects, all fixed and re-proven by `make check` green from a
clean tree (`make clean && make -j && make check`), `-Werror` clean,
finite-difference grad check unchanged, plus targeted execution proofs in
`temp/proofs/`. No format break; no stable-ABI break beyond additive
`INVALID_HANDLE` strictness (wrong-type/stale handles now fail loud).

- Math: per-channel INT8 execution refused loud (`UNSUPPORTED_OP`, dequantize
  first) — was silent smax mis-scale (200x error, err 0); `conv2d_bwd_w` +
  `maxpool2d_bwd` builders + executors verify grad N/C/H_out/W_out — was
  silent partial/wrong gradients (63 vs 1053) + OOB; `test_grad_check`
  copies analytic grads off the scratch arena before reset — was
  use-after-reset by allocation luck.
- Programming: conv overflow guards set `OVERFLOW` (were silent success);
  layernorm/rmsnorm/attention/GQA/conv-bwd OpenMP worker errors propagate
  via shared flags (were `_Thread_local`-lost); v1/v2 save paths set
  `NULL_PTR/IO/OOM/OVERFLOW/LIMIT/INVALID_DTYPE` (were bare -1) and
  `save_stable` maps internal causes (no blind IO); KV-cache API reports
  through the error channel; VM compile early-NULLs + all ~30 execute
  rejects set codes (OOM vs corrupt tape distinguishable); `pool_wait`
  sets `NULL_PTR/INTERNAL/LIMIT`; RoPE `2*head_dim` wrap guarded;
  stable handles carry magic tags (`INVALID_HANDLE` on mismatch) with
  documented lifetimes; `vectors_to_lancius.py` raises `ValueError`
  (no `assert`); `fsync` failures unlink + report `IO` (no false success).
- Operational: CMake globs `src/train/*.c` (was missing train lib);
  `make install` banner `v12R2`; `.gitignore` covers `*.onnx.data` + `temp/`;
  version identity reconciled to `v12R2/V1.2RC2` (README/STATUS/MANIFEST/
  ARCHITECTURE/CONTRIBUTING fixed; `V1.2-RC2` hyphen unified to `V1.2RC2`);
  STATUS validation batch renamed v12R2 + R2 theme + `info/run/eval` +
  manual-only pointers + `quickstart/eval` verbs; `v12R2_SCOPE` V4/V5
  trimmed to essence+pointer (single-owner); KNOWN_LIMITATIONS documents
  per-channel refuse, magic handles, VM/pool/KV error channels, grad-shape
  guards, RoPE guard.
- Proven: `make check` green; `temp/logs/` + `temp/proofs/` hold rebuild,
  gate, CMake-configure, and per-channel/grad-shape/ABI-manual proofs.


## v12R2 (in progress) — mute mathematician <100M, generation scrapped

- Language generation scrapped: `examples/generate_text.c`/`run_llm.c`
  deleted, `makefile` targets + `clean` purged, CLI `generate` fails loud
  (`Use lancius eval`), doctor/TUI switched to `train_micromodel`;
  transformer kernels stay as exact math primitives with known-answer audits.
- Target retargeted: micromodels below 100M params that score math
  (olympiad/millennium), never speak; R2-2 problem encoder `char-v1`
  decision (BPE rejected); R2-6 no streaming generation; docs (`README`,
  `KNOWN_LIMITATIONS`, `STATUS`, `v12R2_SCOPE`) updated.

## v12R2 (in progress) — learn to train micromodels (R2-1..R2-6)

- R2-1: `src/train/lancius_train.c` + `lancius_train.h` (SGD/SGDM/AdamW-decoupled/clip/cosine/warmup-cosine), proven by `audit_train_lib` (SGD/SGDM/AdamW exact, clip scale, schedules, NULL-safety, loss monotonicity).
- R2-2: `text_tokenizer.py` problem encoder `char-v1` (BPE rejected for v12R2: scoring needs bytes, not speaking) + versioned sidecar + SHA256 manifests, proven by `audit_text_pipeline.py` (ASCII/astral roundtrip, sidecar, manifest + tamper-fail).
- R2-3: `train_micromodel` bridge (vendored `.X.bin/.T.bin` or deterministic synthetic, 8->16->1 tanh/MSE, SGD 200 iters, loss `0.291094->0.000010`); `vectors_to_lancius.py` validates rows (no fake graph).
- R2-4: `eval_verifier` harness (tanh/MSE anchors, residual `v(r)=(d-r)/(d+r)` at `0,d/3,d,3d,inf`, weakest-link min, ⊥=-2 absorbing, Gödel idempotent, thresholds); models-side only, no IR opcodes.
- R2-5: `lancius_sandbox.h/.c` (graph caps via liveness peak + node/step bounds + attr finite; weights NaN/Inf abstain; replay bit-identical), proven by `audit_sandbox`.
- R2-6: CLI `eval` verb (vendored e2e), `audit_abi.py` (version + headers/sources), `audit_binding_smoke.py` (headers-only), FP32 parity via existing `audit_fp32_path` 19/19; umbrella headers export train+sandbox; CMake milestone `v12R2`.
- Gates: `make check` extended (train-lib, sandbox, micromodel, eval_verifier, text/abi/binding, `lancius eval`); `check-long` + `check-sanitizers` green.

## despot audit V6 (2026-10-01) — math, runtime, persistence, ops

Hostile formula-by-formula, line-by-line audit of the entire system.
45 defects confirmed by execution and fixed, re-proven by `make check`,
`make check-long`, `make check-sanitizers`, finite-difference grad check
(`8.6e-10`, `5.8e-8`), despot probe, and new `probe_v6`
(`broadcast dim0/1/2/3 4D`, `CE_BWD`, VM rank, layernorm builder).

- Math: BROADCAST 4D backward rewritten exact via permute+reshape+sum_axis
  (was dim2/3 RESHAPE_MISMATCH + dim0/1 INVALID_RANK on 4D; dim2/3 flatten
  was mathematically wrong, summing post dims too); `CE_BWD` ctor requires
  2D + scalar grad (was silent g[0]-only); `CE_BWD` exec requires xe==ye==R*C
  + ge==1 (was OOB); `conv_bwd_w` stride/pad guards (was missing);
  LAYERNORM/RMSNORM exec require input elems == output elems (was OOB).
- Runtime: VM ndim!=2 rejected (was 0D/1D compiled to Rx0); compiler
  validates inputs before reg_map (was NULL+OOB); VM tape OOB guarded;
  out_reg + program invariants validated; RELU/SOFTMAX input==output dims,
  SUM out==1x1 enforced; scheduler validates inputs before deref on
  ATTENTION/ADD/MATMUL/MUL/SUB/TRANSPOSE/SUM/BROADCAST/GQA (was NULL-deref);
  all silent returns set NULL_PTR/GRAPH_INVALID; parallel skips set errors;
  threadpool create sets OOM/INTERNAL, submit sets LIMIT/OOM/GRAPH_INVALID,
  grow is malloc+linearize+free (was realloc-UAF + leak + silent drop);
  arena grow checked + fit re-check (was wrap to 16MB + OOB); static pool
  32B-aligned base required on plan path, bump path aligns start;
  CLI uses posix_memalign 32B.
- Persistence: v2 save mkstemp+fsync+rename (was predictable .tmp);
  per-channel save refused (was silent drop); ftello/off_t + empty graph
  savable (was long truncation + reject); loader sets errors everywhere,
  ndim==0 rejected, INPUT 2/3/4-D only, CONST 1..4-D round-trips, ROPE
  persistable, INT8 scale >0 finite validated; v1 save tmp+rename + FP32
  branch (was truncate + drop); v1 load errors + INT8 scale + FP32 branch;
  quantizer never clears sticky error, per-tensor drops stale per-channel,
  dequant checks per-channel scale + frees stale FP64; fusion requires shape
  equality; conv_bwd/maxpool_bwd/gqa builders validated; vision BWD
  validated + NULL_PTR; runtime queries set errors; stable API scratch
  allocate-first.
- Ops: `manage_datasets.py` chunked capped MNIST/CIFAR (was unbounded
  read); `onnx_to_lancius.py` 2GB pre-stat (was unbounded load);
  `distill_prm800k` realloc tmp, fopen/malloc/fwrite/fseek checks;
  `run_trained_batch`/`parity_runner` unified cleanup + checked elems +
  short-read/write fail; `train_cifar10` tar-slip member validation;
  `make clean` removes `.d` files.

## hardening batch V5 (2026-09-30) — threadpool, IR honesty, example hardening

Comprehensive bug-fix campaign across threadpool, IR, compiler, runtime,
examples, and Python tooling. 12 defects fixed and re-proven by
`make check`, `check-sanitizers`, and despot truth probes.

- Threadpool: queue growth use-before-initialization fixed (was reading from
  uninitialized `nq` buffer during realloc; now reads from `pool->queue`).
- Security: command injection in `distill_prm800k` fixed (replaced `system()`
  with `mkdir()`).
- IR: silent NULL returns fixed — `lancius_matmul_batched`,
  `lancius_cross_entropy`, `lancius_reshape`, `lancius_flatten`,
  `lancius_gqa`, `lancius_permute` now set error codes on validation failure.
- Optimizer: error clearing on success fixed (no longer masks prior errors).
- Quantizer: zero-scale check added in `lancius_dequantize_graph` (validates
  scale > 0 and finite before dequantization).
- Scheduler: cross-entropy consistency fixed (forward and backward now use
  the same R/C source; output shape validated).
- Memory planner: free block splitting now maintains 32-byte alignment.
- Stable API: duplicate `#include` removed.
- Serialization: `fprintf`/`printf` removed from library code (v1 and v2).
- Vision ops: `fprintf` replaced with `lancius_set_error`.
- Examples: `parity_runner` and `run_trained_batch` hardened (unchecked
  allocations, ignored I/O returns, NULL derefs fixed).
- Python: `onnx_to_lancius.py` shape filtering fixed (interior 1s preserved).
- Autodiff: NOP comment clarified (no null pointer dereference).

## hardening batch V4 (2026-09-28) — race conditions, memory safety, quantization, portability

Comprehensive bug-fix campaign across autodiff, kernels, serialization, CLI,
build system, and Python tooling. 26 defects fixed and re-proven by
`make check`, `check-sanitizers`, and pytorch parity.

- Autodiff: BROADCAST backward now correctly reduces over broadcast dimensions
  (was passing grad_out unchanged); NULL checks on `fwd_n->inputs` throughout;
  OOB reads on shape/axes arrays fixed (now pads to 4D); off-by-one in node
  capacity check fixed.
- Kernels: race condition in `kernel_conv2d_bwd_in` fixed (thread-local
  accumulators); race condition in MaxPool2D backward fixed (thread-local
  accumulators).
- Memory: memory leaks in IR node allocation fixed; `abort()` removed from
  library code (replaced with `lancius_set_error` returns); all `fprintf`/`printf`
  in library code replaced with `lancius_set_error`.
- Stable API: dangling `wrapper->sched` fixed; `set_owner` now updates
  `int8_owner`.
- Serialization: portability fixed (`uint64_t` sizing, byte swapping);
  CRC32 table init race fixed (`call_once`); NOP IDs no longer mapped to NULL;
  double-read for CRC eliminated (now computed during parsing).
- Threadpool: `lancius_pool_wait` now accepts a timeout parameter.
- Bytecode VM: overflow checks added.
- Quantization: per-channel quantization support added; dequantization support
  added.
- CLI: command injection fixed (now uses `fork+execvp` instead of `system`).
- Python scripts: security fixes, stale version references removed, error
  handling improved.
- Build system: version consistency enforced, `-Werror` added, Threads
  dependency fixed; `train_cifar10` now links `-lpthread`; dependency tracking
  improved; `.gitignore` updated with missing entries; `lancius.pc.in` version
  fixed.
- Code quality: magic numbers replaced with named constants throughout.

## despot audit V3 (2026-09-28) — every live bug found and implemented

Four forensic sweeps, ~70 code-backed defects, all fixed and re-proven
(`make check`, `check-sanitizers`, despot probe, pytorch parity 3.42e-07):

- Kernels: matmul/conv index-overflow guards, bwd_in stride guards,
  layernorm/rmsnorm degenerate is NUMERICAL (was silent beta/zeros), RoPE
  int-wrap guard, KV-cache hidden/malloc guards, NULL paths set errors.
- Scheduler: CE fwd R/C + shape guards, FP32/INT8 matmul K-match (was OOB),
  FP64 M*K/K*N overflow, elementwise input-size checks, ROPE qk-size +
  offset checks, softmax zero-guard + Inf, permute shape correspondence +
  checked indices, static-plan skips failed assignments, peak/required set
  errors (bounded executor cannot under-alloc), abort-free hot paths kept.
- Vision: inputs/input_count guards on every branch (was NULL+0 deref),
  conv H_out verification vs n->shape, pool index guards, INT8 scale NaN/Inf
  rejected, silent returns set errors.
- IR/autodiff: alloc_node rt-OOM returns NULL, matmul sets errors and stays
  2D (executor is 2D), f32 ownership split (was: leak + free of external),
  broadcast_4d true compat check, bwd_w validation, fused-clone rt attach +
  no aliasing + id-cap guards, loss-node membership/range checks, seed NULL
  aborts, inputs[2] guarded, INPUT clone keeps int8/f32/dtype/scale, NULL
  grad aborts (was neutral-skip), unhandled forward op aborts, permute axes
  validated, builders set SHAPE_MISMATCH (was silent NULL).
- Planner/threadpool/VM/optimizer/quantize: zero-size plan aborts (was
  offset-0 overlap), pool queue grows (was racy inline run) + shutdown
  reject + OOM error, VM materializes CONST (was garbage regs) + inputs
  checks, fusion validates stolen inputs, quantizer syncs rt scale + frees
  stale int8 + skips non-finite max.
- Persistence: v1 checked writes + tmp-less partials unlinked + NULL guards
  + no abort() + ndim 1/3 loads (was 2D coercion) + view-source validation +
  double-free removed (both weight paths + fail path); v2 tmp+rename saves,
  streamed CRC (no 800MB malloc, no long truncation, no seek-bypass),
  duplicate-NOP seen-list, invalid dtype fails, u64 narrowing kept.
- Interop/python: converter true input ranks (was: padded count always 4),
  Reshape rank from resolved dims, packed-field range checks, Gemm byte
  context, write errors + crc0->1; ONNX exporter 2GB cap + header checks +
  checksum==0 refuses (--allow-legacy opts in); pytorch exporter None/cap/
  arity/perm/stride checks + multi-input trace dummies; datasets no-shell
  git clone + cwd-jail cleanup + tar/zip-slip guards + download try/except.
- Operator/examples: CLI fork+exec for user paths (was: 4 shell-injection
  sites) + truncation fails + fread short-read fails + strtol topk/show +
  TUI drain + TUI show passed; trainers validate files/magic/counts/sizes,
  check OOM/graph/schedule, guard grad/loss NULLs, fix cifar eval counting
  (+evaluated denominator) + save check, fix verifier arena use-after-reset
  (heap copies) + worst-step max metric + per-iter g2 destroy + full cleanup
  on fatal paths; run_edge caps + cleanup + rc=1; generate_text cleanup +
  rc propagation; run_llm 3D builders + overflow + output checks.
- Proven: `make check` green (73/73, 265/265, despot probe, verifier with
  corrected worst-step 1.34→0.0013), `check-sanitizers` clean, pytorch
  parity exact.

## operator TUI perfection (2026-09-28) — ordinary users guided, offline honest

- New verbs: `status` (operational snapshot), `models [--check]` (list plus
  validate local models), `demo` (one-command install proof), `help [verb]`
  (plus per-verb `--help` everywhere; `run --help` no longer unknown-arg).
- `doctor` tells the truth: core MISSING fails, training data absent is an
  optional-data warning (was blanket READY), plus network (curl, 5s cap) and
  disk-free sections.
- `train` pre-checks data before work (suggests the exact pull command),
  `--dry` shows binary plus data plus time hint; verifier seconds, mnist
  minutes, cifar10 hours with an explicit are-you-sure in the TUI.
- `run` validates mode/fill/topk/show with suggestions, checks model and
  `--input` files first, explains `--input` size mismatches in bytes.
- `info` flags training-only (`_BWD`) and reserved (`EMBEDDING`, `KV_*`)
  ops, prints human dtype names, hints at `lancius models` on missing files.
- `convert`/`export` pre-check inputs, scripts, and python deps (no raw
  tracebacks); `datasets pull` validates names and refuses cleanly offline.
- TUI rebuilt around direct calls (no `./lancius` re-exec for internal
  verbs, error codes preserved), with header status, plain-language menu
  plus time guide, `help` entry, per-prompt defaults and back (empty),
  validation loops, cifar10 confirm, pause-after-command on ttys, last-status
  line, and `NO_COLOR`/`TERM=dumb`/non-tty safe output.

## despot truth V2 (2026-09-28) — every remaining lie closed, re-proven

- Autodiff truth: `broadcast_to_shape` (any 1..4-D scalar lift); `SUM` grad
  exact for any ndim (was `[1,1]`-for-3D); `SUM_AXIS0/1` + `RESHAPE` VJPs
  added (were silent drops); transformer forward cloned so `fwd_to_full`
  stays complete; `_BWD` in forward returns NULL; N-dim partial broadcast
  reduction fails loud (no `SUM_AXIS_ND` yet) with sticky-error abort of the
  whole training graph; `accum_grad` returns `1/0` with all `NULL` paths
  checked; `add/sub/mul` set `SHAPE_MISMATCH` (was silent NULL).
- Executors: permute stride products checked; batched-matmul batch offsets
  checked (`M·K`, `K·N`, `M·N` + `batch·elems`); liveness/static/parallel
  paths use `_checked` bytes/elements (no abort); `SUM`/`SUM_AXIS`/`TRANSPOSE`
  shape-validated; INT8 Add row-bias-only with FP64 fallback; INT8 matmul
  `scale_a=1.0` for all-zero (consistent with quantizer skip).
- Kernels: attention/GQA `NaN→NUMERICAL` (was silent zeros); KV-cache
  `max/sum NaN→NUMERICAL` (`-inf`/zero stay zeros); GELU documented as
  tanh-approx; `LANCIUS_NORM_EPS=1e-5` pinned.
- Vision: INT8 zero-scale reports `NUMERICAL` (was `INVALID_SHAPE`);
  `MAXPOOL_BWD` output bytes checked.
- Persistence: `checksum==0` doc fixed to rejected-by-default; `u64→size_t`
  narrowing checked; `BROADCAST` loads any 1..4-D.
- ONNX: Conv `dilations/group/auto_pad` rejected; MaxPool
  `pads/dilations/ceil_mode/auto_pad` rejected; Reshape dead code removed.
- Training honesty: CIFAR raw-loss abort (`NaN/>1000/<0` returns 1);
  MNIST raw-loss abort + accuracy gate; both trainers exit 1 at ≤ chance;
  `test_ffi_error` exits 1 on unexpected success/non-NULL handle.
- Docs: new `docs/DESPOT_TRUTH_V2.md` (full math/programming/operational
  audit with formulas and proofs); `docs/ARCHITECTURE.md`,
  `KNOWN_LIMITATIONS.md`, `MANIFEST.md`, `STATUS.md` updated; temp execution
  under `/tmp/opencode/lancius-despot-logs`.
- Proven: `make check` green; `test_grad_check` (`8.6e-10`, `5.8e-8`);
  `probe_v2` (SUM-3D `BROADCAST ndim3`, RESHAPE, SUM_AXIS, `broadcast_to_shape`,
  N-D partial fail-loud, attention NaN→NUMERICAL) all truth holds.

## v12R2 (unreleased) — learn to verify

First work toward the R2 mandate (see `docs/v12R2_SCOPE.md`): the framework
gains only generic trainable primitives so models can learn the
extended-boolean verifier scheme. Truth semantics stay models-side.

- Core: `TANH`/`TANH_BWD` (bounded activation saturating the fluid scale)
  and `MSE`/`MSE_BWD` (regression against step labels in [-1,1]) across
  IR builders, scheduler executors, autodiff VJPs, and v2 loader
  forward cases (ids appended at the end; v11S+ files load identically).
  `_BWD` nodes stay non-serializable, like all training artifacts.
- Gates: 6 new known-answer checks (tanh(0/±1), MSE == 1/3); new
  `train_verifier_head` example trains a tanh-headed MLP by MSE with
  weakest-link credit through the argmin step — loss falls, analytic
  gradients match finite differences to ~1e-11, scores stay in [-1,1],
  all in `make check`.
- Pipeline: `distill_prm800k.py` converts PRM800k step rows to fixed-dim
  numeric vectors + {-1,0,+1} targets with manifests and sha256;
  honestly reports the vendored subset is single-class (+1 only).
- Python-to-C: stdlib-only `distill_prm800k.py` retired in favor of
  `examples/distill_prm800k.c` (self-contained JSON + sha256, no
  dependencies) — byte-identical `.bin` output on all 14,564 vendored
  steps, ASan/UBSan clean including hostile inputs, `--selftest` proofs
  in `make check`. Third-party-bound scripts (torch/onnx/ort/network)
  stay in Python: porting those buys nothing but difficulty.

## v12R1 / V1.2RC1 — 2026-09-21 — hardening plus numerical correctness

First development milestone of the v12 cycle (R1 phase), built on the v11S
stable baseline. Three batches, no format / stable-ABI break beyond additive
error codes:

Hardening batch:

- Scheduler: broadcast column/identity fix, RMSNorm 3D hidden fix,
  parallel FP32 dispatch + FP32 reset hygiene, cycle returns NULL +
  GRAPH_CYCLE, matmul overflow guards, XEnt-bwd numerical guard,
  ROPE even-dim check, permute/batched validation, pool offset bounds
  (`plan->max_id`), parallel/CONST OOM errors.
- Bytecode VM fails loud on unsupported ops; VM input/dim checks.
- `onnx_to_lancius.py`: strict (unknown op / unmapped input / bad perm /
  unresolvable Reshape raise), real CRC32 in header.
- Arena/IR: create/alloc/track/realloc guards; builders validate shapes
  (attention, layernorm/rmsnorm gamma, swiglu, broadcast); fixed
  `bind_external_int8`, `set_owner`, `release_owned` FP32 leak.
- Kernels: null/zero/overflow guards everywhere; attention/GQA
  `-INFINITY` causal sentinel; GELU clamp removed; RoPE odd-dim refuse;
  KV-cache zero-len guards; MaxPool `-INFINITY` + NaN propagate;
  INT8 zero-scale is now a loud error; quantizer clamp + skip-if-INT8.
- Planner/threadpool: all allocs checked, id bounds, overflow-safe
  offsets, threadpool create/teardown hardening.
- Persistence: v2 save CRC fail-closed + `w+b` read-back fix (was silent
  crc=0), v1 loader ndim/duplicate-id/unknown-op hardening, v2 header
  reserved-field + duplicate-NOP rejection, stable API error-map
  completion + FP64-only `read_output` honesty + checked counts.
- Audits updated to `-INFINITY` / unclamped GELU references.
- Removed 15 stale `*.bak*` / `*backup*` files.

Numerical-correctness batch (hostile audit of every numeric path; each
confirmed defect fixed and re-proven by independent execution):

- Scheduler/IR/VM: N-dim broadcast `ADD`/`SUB`/`MUL` (IR emits
  `max`-per-dim output shape; scheduler + VM execute strided broadcast;
  was flat-loop wrong + OOB); softmax zero-sum guard in scheduler and VM.
- Persistence: v2 CRC required by default (`LANCIUS_ALLOW_LEGACY_UNVERIFIED=1`
  opts into legacy unverified loads); O(1) duplicate-ID detection;
  sparse-ID bounds; streaming weight skip; sticky-error clearing on success.
- Runtime: attention cache/heads/dim validation, cache-less long-context
  decode rejected, GQA Q/K/V shape checks, RMSNorm gamma/divisibility
  checks, `_checked` counters on execution/planning/copy paths,
  `FLATTEN`/`RESHAPE` element-equality verification.
- Kernels: INT8 `int64` accumulators (conv + mixed-precision matmul), real
  overflow guards (dead `&& 0` removed), OOM error reporting for
  thread-local and Flash/GQA scratch buffers.
- Core: arena failures carry error codes; `dtype_size(invalid) = 0` with
  `bytes_checked` rejection; `checked_product_shape(NULL)` fails.
- Stable API: additive error codes `GRAPH_CYCLE`/`OVERFLOW`/`NUMERICAL`/
  `INVALID_HANDLE` replace lossy collapsing.
- ONNX: Reshape `0`-copy vs `-1`-infer, Gemm `transA`/`alpha`/`beta`
  rejection + transpose clone-on-write, symmetric-only Conv pads/strides
  and square-only MaxPool, symbolic-dim rejection, static-batch export.
- Training: CIFAR-10 `[-1,1]` normalization matching PyTorch reference,
  He init on MNIST, identity-based parameter binding, per-batch grad
  zeroing, identity-tracked eval logits, raw-vs-clamped loss logging.
- Audits: `audit_modern_llm`, `audit_flash_attention`,
  `audit_threadpool_parity`, `audit_ffi`, `audit_pytorch_parity.py` now
  propagate failures via exit codes.

Despot truth batch (every remaining lie found and implemented):

- Planner records freed offsets: diamond-graph reuse no longer overlaps
  live tensors (was silent corruption on second reuse).
- Broadcast upgraded to trailing-rank (NumPy) semantics in validator, IR
  builders, and scheduler, with per-dim compat guards and bounds checks;
  incompatible shapes rejected, never read out of bounds.
- Conv index math in `int64` (was `int` truncation); KV-cache attention OOM
  reports instead of emitting zeros; cross-entropy forward degenerate
  denominator is `NUMERICAL`, matching backward (was `1e30` sentinel).
- Autodiff: scalar-reduction OOB fixed, 4D `CONST` cloning preserved,
  incompatible accumulation fails loud instead of dropping gradients.
- Scheduler fail-closed on wave-cap overflow; static executor uses
  `_checked` sizing with FP32 binding and NOP skipping; sanitizer gate
  restores a clean build afterwards.
- Audits: `audit_nan_injection`, `audit_memory_pool`, `test_grad_check`,
  `test_path_bg`, `test_torture` (real cycle test), `fuzz_lancius`
  (safe-rejects separated), `audit_internals` (softmax normalization),
  `audit_modern_llm` (GQA values) all propagate failures; new
  `audit_despot_probe` pins broadcast/planner/CE truth in `make check`.
- ONNX: Gemm always clones on transpose (never mutates the shared
  initializer — was order-dependent double-transpose); Reshape preserves
  the batch dim (was forced to 1); `audit_trained_reality.py` exits
  nonzero below 95/100.
- Stable API oversized-input hole proven closed by `audit_fault_injection`
  (11/11).

## v11S / V1.1 — Stable Release

### Changed
-   Model format v2 frozen with CRC32 body integrity verification
-   EXTERNAL_WEIGHTS flag reserved and rejected by loader
-   Stable C API expanded: model load/save, tensor introspection
-   `lancius_read_output` rejects undersized buffers (no silent truncation)
-   Scratch arena auto-sized from liveness analysis
-   Version identity consistent across all documents
-   Full validation suite green (make check, check-long, sanitizers)

### Security
-   CRC32 integrity check on model body (bytes 48..EOF)
-   Reserved header flags rejected at load time

## v11A3 / V1.1-AlphaRC3 — Freeze & Hardening

### Changed
-   Feature freeze: no new operators, runtime subsystems, or training features
-   Loader and model-format validation hardening
-   Sanitizer and fuzz validation expansion
-   Regression-test expansion
-   Documentation cleanup and version-identity consistency
-   Release-candidate preparation for v11S

## v11A2 / V1.1-AlphaRC2 — Transformer Runtime Usability

### Added
-   Dedicated KV-cache runtime object
-   Cache-aware attention execution
-   Explicit prefill and generation execution flows
-   First-class 3D transformer tensor construction (`lancius_input_3d`)
-   Transformer known-answer audit (LayerNorm, RMSNorm, GELU, SwiGLU, RoPE,
    attention, KV-cache parity, prefill/generation parity, GQA)
-   FP32 execution foundation (matmul kernel, scheduler dispatch,
    serialization, path audit)
-   Stronger v2 loader validation

### Improved
-   Reduced demo-style graph mutation in transformer examples
-   Scheduler buffer lifecycle and repeated-execution hygiene

## v11A1 / V1.1-AlphaRC1 — Foundation & Runtime Honesty

### Added

-   Development milestone contract
-   Hardened runtime validation
-   Expanded testing infrastructure
-   Stable API boundary
-   Improved documentation

### Improved

-   Memory safety checks
-   Graph validation
-   Numerical stability
-   Runtime reliability

### Removed

-   Experimental GGUF export path from stable distribution

### Deferred To Future Releases

-   GPU backends
-   Dynamic execution
-   Expanded training support
-   Additional deployment targets

## Unreleased -- V9 bottom-up audit, layers 1 and 2, and the mechanics guide

- **Bottom-up audit, layer 1 (train-lib).** Four of seven public train-lib entry
  points had never been checked against a primary source. `sgd_step`,
  `sgdm_step`, `clip_grad_norm`, and `lr_warmup_cosine` are now compared against
  `torch.optim.SGD`, `torch.nn.utils.clip_grad_norm_`, and HuggingFace's
  `get_cosine_with_min_lr_schedule_with_warmup`: **169/169**. Two divergences
  are characterised rather than hidden -- torch's `max_norm/(norm+1e-6)` lands
  strictly below `max_norm` where Lancius's exact ratio lands on it, and
  Lancius clamps the learning rate to `lr_min` past `total` where HuggingFace's
  cosine climbs back up.
- **A hole in the oracle harness.** `oracle_gate.sh` built its probes in an
  unguarded loop with no failure aggregation, so a probe that failed to compile
  was skipped and **the gate still exited 0**. Now guarded and verified by
  deliberately breaking a probe.
- **Bottom-up audit, layer 2 (conv2d, reductions, softmax).** conv2d was checked
  against a NumPy reference written by the same author as the kernel; reductions
  were checked structurally only; softmax was checked only for sum-to-one and
  shift invariance -- both satisfied by a wrong implementation. Now compared
  against PyTorch: **11/11** and **13/13**. conv2d is confirmed cross-correlation
  (kernel NOT flipped) with the flipped convention asserted to differ, and every
  reduction asserts that the transposed axis would differ.
- **New: `docs/HOW_IT_WORKS.md`.** The canonical guide to how a model is
  defined, processed, executed, trained, and proved correct -- the pipeline stage
  by stage with real API names and files, the 50-op operation set and its
  conventions, the three execution modes, the training path, the verification
  discipline with what each gate can and cannot prove, the procedure for adding
  an operation, and the honest limits.
- **Standing state: 276 external comparisons, 0 skipped**, mutation gate 18 caught
  and 0 holes. `KNOWN_LIMITATIONS.md` now records the one newly-found unchecked
  path (softmax backward has no external oracle).
