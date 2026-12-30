# Lancius Current Status

Current release candidate: **V1.3-RC1** (tag `V1.3-RC1`, version `v1.3.0-rc1`)
Internal line: **v13R1** - Training Framework
The V1.2-Stable notes below are the inherited baseline; the training framework
line is summarized in `docs/releases/v13R1/GITHUB_RELEASE_V1.3-RC1.md`.

Previous stable baseline: **V1.2-Stable** (public tag `V1.2-Stable`, version
`v1.2.0`, internal line `v12R2`, released **2026-12-02**; its own baseline was
V1.1-Stable). Canonical notes:
`docs/releases/v12R2/GITHUB_RELEASE_V1.2-Stable.md`.

V1.2-Stable consolidates the `V1.2-RC3.x` model line and closes the v12R2
milestone. It publishes the compact four-family I6 verifier set (RC3.4), the
I7 wide verifier configuration, its corpora and checkpoints, and the expanded
stress audit. It also corrects training/runtime numerics and hardens the C
tree for cross-compiler and cross-architecture builds. The v2 model format and
stable C ABI are unchanged since V1.1-Stable.

## Phase

The current phase is **v13R1**, shipped as the release candidate **V1.3-RC1**
(2026-12-14): the training-framework line — sparse-target LM training and
generation, the decode/sampling stack, policy optimization (GRPO/PPO/DPO),
dynamic shapes, distributed execution, serving, and the
interop/precision/observability subsystems — built additively on the
V1.2-Stable baseline. Its gate standing is recorded in
`docs/releases/v13R1/GITHUB_RELEASE_V1.3-RC1.md`. The v13 progression
(`S → R1 → R2 → R3 → S`) continues from here; V1.2-Stable is the stable
endpoint of the v12 cycle, the inherited baseline, all gates green.

V1.2-Stable is the **stable** endpoint of the v12 cycle
(progression `S → R1 → R2 → R3 → S`; v12R2 was the R2 phase).
The cycle proved Lancius can learn and that the sources are portable across
compilers and architectures. v12R1 / V1.2RC1 (hardening plus numerical
correctness) and V1.1-Stable are the inherited baselines, all gates green.

## Current milestone: v13R1 — shipped as V1.3-RC1

The v13 series is dedicated to **Lancius Generation 2 Models**. v13R1, its
first development milestone, shipped as **V1.3-RC1** (2026-12-14) carrying the
training-framework line; the canonical record of what shipped is
`docs/releases/v13R1/GITHUB_RELEASE_V1.3-RC1.md`. The v2 model format and the
stable C ABI are unchanged from V1.2-Stable; the only compatibility edge is
that models using the new opcodes (74-78) need V1.3-RC1 or later. The
post-RC1 working tree (unreleased, 2026-12-23) appends opcodes 79-80
(`LOG_SOFTMAX`, `LOG_SOFTMAX_BWD`).

The original v13R1 plan (`docs/v13R1_SCOPE.md`, written at the V1.2-Stable
cut) scoped the milestone as the Generation 2 model line itself. That model
line grew instead as the research track under `generation_2/` — the 2M
verifier line (2M1-2M8) and the 2MC creation track, whose first trained
creation-only model is 2MC1 — see `generation_2/2MC/README.md`. 2MC5
landed N0–N5 on 2026-12-23 (`generation_2/2MC/2MC5/README.md`), and 2MC6
landed on 2026-12-26 (`generation_2/2MC/2MC6/README.md`): the Python mirror
of the exact-structure primitives, four new procedural task families (2256
tasks), seven trained component experiments (5 seeds) and a 162-check gate
(174 with the ignored seed-1..5 result artifacts present).
The post-RC1 tree also added the central training framework's exact-structure
primitives (`include/lancius/lancius_exact.h`, `src/train/lancius_exact.c`);
their 193-check audit `audit_exact_train` and trainer `train_exact6` run in
`make check`. The scope
document is retained with a status banner; this release's notes are the
binding record of what actually shipped.

Next on the v13 progression: RC2/RC3 hardening toward the `v13S` stable
candidate. Generation 2 model work continues in `generation_2/` under the
same gate discipline (strict compile, sanitizers, oracle, physics, mutation).

Historical baseline (v11A3 gate, complete):
- `make check` green
- `make check-long` green
- sanitizer validation green
- malformed model loading safely rejected
- version identity consistent
- model format v2 frozen with CRC32 integrity
- stable C API covers core inference workflow

Live gate for this release is the Validation batch below. The cross-compiler
and cross-architecture matrix is recorded in
`docs/releases/v12R2/GITHUB_RELEASE_V1.2-Stable.md` and summarized there.

## RC3.x point releases (V1.2-RC3.1 → V1.2-RC3.4, historical)

The RC3.x line carried development point releases. RC3.4 changed training and
runtime numerical behavior but kept the v2 model format and stable C ABI.
`V1.2-Stable` supersedes the line; the four releases below are retained for
provenance. The final point was `V1.2-RC3.4`.

### V1.2RC3.1 (2026-10-24): shell fixes + model-release lineage

The first point release fixes four composition-layer defects only (I2's
removed-sentinel repo resolution + CLI locator backport, the CLI's three stale
root-relative binary probes reporting 0/5 on a built tree, the
`train_i3`/`train_i4` missing-BINS makefile omission, and the
`generation_1` README/card count drift including the I1 58M claim and the
"12 clones" pool wording), and puts I4 in the tree ahead of its release
assets. Verified per fix in `CHANGELOG.md`; `make check` RC=0 with the batch
in tree. The I3 verifier and the I4 export are the RC3.1 assets; provenance
blocks in `docs/releases/v12R2/GITHUB_RELEASE_V1.2-RC3.1.md`.

### V1.2RC3.2 (2026-11-06): I6 verifier lands; I5 rules engine

RC3.2 brings the I6 lineage into the tree — `examples/train_i6.c`
(65→4096→2560→5, fused cross-entropy, warm start from the I3 ALU pool, pinned
normalizer, hard-negative mining, checkpoint/resume, `--verify-lancius`),
`generation_1/I6/gen_data_i6.py`, `run_big_i6.py`, `paths.py`, and the model
card — alongside the I5 generic decision-surface trainer and its evaluation
and acquisition tooling. Corpus/model/result directories remain generated and
gitignored. Full enumeration in `CHANGELOG.md`; release notes in
`docs/releases/v12R2/GITHUB_RELEASE_V1.2-RC3.2.md`.

### V1.2-RC3.3 (2026-11-23): I6 corpus clean + all four experts (historical)

The corpus label-noise floor is removed
(`verifier5.level_realized()` is the single source of truth; the generator
refuses unrealized labels; 0 conflicting labels across 11,349 train / 3,655
test overall feature keys), feature 57 is `n_wrong` instead of `mean_rel`,
and the verdict is continuous — expected level under the 5-class softmax,
clipped to `(-1+1e-6, 1-1e-6)`, with `-2` reserved for non-logic faults.
All four family experts are trained and exported; see the table below. Full
enumeration in `CHANGELOG.md`; release notes in
`docs/releases/v12R2/GITHUB_RELEASE_V1.2-RC3.3.md`.

### V1.2-RC3.4 (2026-11-25): compact I6 experts + complete audit bundle

RC3.4 uses four fresh 65→128→64→5 experts (17,029 parameters each), seven
checker-derived features, algorithm-held-out splits, and independent
continuous MAE/MSE. Each expert scored 100% exact agreement on 741,544
overall and 2,785,441 local-step generated labels; 68,056 condition slices
were all exact. These are generated feature-rule verdict results, not a
human-judged math benchmark. The release attaches exports, training
checkpoints/logs, the 233,381-row corpus and normalizer, and the full
scenario-/step-level stress outputs. Numerical training corrections and
obsolete external-data integration removal are also included. Details are in
`docs/releases/v12R2/GITHUB_RELEASE_V1.2-RC3.4.md`.

## I6 verifier status (historical V1.2RC3.3 release)

I6 keeps the proven `65 → 4096 → 2560 → 5` shape (10,771,461 parameters),
warm-starts from `generation_1/I3/alu_pool/alu_01.lancius`, and routes rows
to four family experts by `FAM_ID` (feature index 58): algebra, calculus,
linear algebra, number theory. The corpus is
`generation_1/I6/corpus_clean/` — 186,824 train / 46,706 test rows over 150
algorithms and 5 levels.

The previously published sub-millilevel results are withdrawn: the MAEs were
computed from argmax labels, and the MSEs were estimated as `MAE²`. A direct
continuous-output audit of the saved artifacts found MAE ranges of
0.252607–0.258127 (algebra), 0.005315–0.010808 (calculus),
0.003623–0.012003 (linear algebra), and 0.417701–0.420918 (number theory)
across two evaluation paths. All miss the `1e-3` target. Corrected MSE for
those artifacts has not been established. Training settings and export
history are in `I6_TRAINING_STATUS.md` and `generation_1/I6/README.md`.

## I6 release status (V1.2-RC3.4, shipped in V1.2-Stable)

The current release uses four 65 → 128 → 64 → 5 experts, fresh
initialization, seven checker-derived semantic coordinates, and
algorithm-held-out train/validation/test splits. The 233,381-row corpus has
zero label-rule mismatches and no algorithm overlap between splits. The
held-out test metrics for all four experts pass the strict `1e-3` gates for
both continuous expected-level MAE and independently computed per-row MSE,
for overall rows and local-step rows. The 150-algorithm stress sweep matched
all generated labels exactly across five levels and three tiers; see the I6
README for condition-level continuous metrics and the I3 baseline comparison.

## v12R2 theme: mute mathematician learns (R2-1..R2-6, completed in V1.2-Stable)

v12R1 fail-loud numerics kept; R2 proves learning: R2-1 train-lib (SGD/SGDM/AdamW-decoupled/clip/cosine),
R2-2 char-v1 encoder + manifests, R2-3 micromodel bridge (0.291094->0.000010),
R2-4 eval_verifier harness, R2-5 sandbox caps + replay, R2-6 CLI eval + ABI/binding + FP32 parity.
Generation scrapped (mute scores, never speaks). See `CHANGELOG.md` R2-1..R2-6 and `docs/v12R2_SCOPE.md`.

## v12R1 theme: hardening plus numerical correctness (inherited baseline)

Bottom-up correctness pass over all layers, then an adversarial,
formula-by-formula audit of every numeric path. Each confirmed
defect fixed and re-proven by independent execution.
Full per-batch record lives in `CHANGELOG.md`; essence only here
(see also `docs/DESPOT_TRUTH_V2.md`):
- N-dimensional broadcast `ADD`/`SUB`/`MUL` correct in scheduler, IR shape
  inference, and bytecode VM (was flat-loop wrong + OOB)
- Softmax zero-sum guard in scheduler and VM
- v2 CRC required by default (`LANCIUS_ALLOW_LEGACY_UNVERIFIED=1` opts into
  legacy); O(1) duplicate detection; sparse-ID bounds; streaming skip
- Attention cache/heads/dim validation; cache-less long-context decode
  rejected; GQA shape validation
- INT8 `int64` accumulators; real overflow guards; OOM error reporting
- Aborting counters replaced with `_checked` + error returns on execution,
  planning, and copy paths
- ONNX strictness (Reshape `0`/`-1`, Gemm clone + `alpha`/`beta`/`transA`,
  symmetric Conv/Pool, static batch)
- Training alignment (`[-1,1]` CIFAR norm, He init, identity binding,
  identity-tracked eval logits)
- Widened stable FFI error codes; false-green audits propagate failures
- Despot truth batch: planner offsets recorded (diamond reuse sound),
  trailing-rank cross-rank broadcast with compat guards, int64 conv indices,
  KV-cache OOM reporting, CE degenerate is NUMERICAL, Gemm always-clone,
  Reshape preserves batch, torture cycle test is real, GQA values verified
- Despot truth V2 (2026-09-28): `broadcast_to_shape` any 1..4-D; `SUM`
  (any ndim), `SUM_AXIS0/1`, `RESHAPE` VJPs exact; N-dim partial broadcast
  fails loud with whole-graph abort; permute/batched-matmul offsets checked;
  no abort on hot paths; INT8 Add row-bias-only; INT8 `scale=1.0` all-zero;
  attention/KV/GQA NaN→NUMERICAL; GELU tanh-approx documented;
  `LANCIUS_NORM_EPS` pinned; vision `NUMERICAL` scale + checked pool-bwd;
  `u64→size_t` checked; ONNX dilation/group/pads/ceil rejected; trainers
  raw-abort + chance-gate; `test_ffi_error` exits 1 on unexpected success; see
  `docs/DESPOT_TRUTH_V2.md` and `probe_v2` (`/tmp/opencode/lancius-despot-logs`)
- Hardening batch V4 (2026-09-28): BROADCAST backward race-condition fixes
  (thread-local accumulators in conv2d bwd_in + MaxPool2D bwd); autodiff
  NULL checks + OOB fixes; IR memory leaks fixed; `abort()` removed from
  library code; stable API dangling pointer fixed; serialization portability
  (uint64_t, byte swapping, CRC32 call_once); threadpool timeout; VM overflow
  checks; per-channel quant + dequant; CLI fork+execvp; Python security fixes;
  build system hardening (-Werror, Threads, version consistency)
- Hardening batch V5 (2026-09-30): threadpool queue growth use-before-init fixed;
  command injection in distill_prm800k fixed; IR silent NULL returns fixed (6 locations);
  optimizer error clearing on success fixed; quantizer zero-scale check added;
  scheduler cross-entropy consistency fixed; memory planner alignment fixed;
  stable API duplicate include removed; serializer fprintf/printf removed;
  vision ops fprintf removed; example files hardened (parity_runner, run_trained_batch);
  ONNX converter shape filtering fixed; autodiff NOP comment clarified
- Despot audit V6 (2026-10-01, 45 defects): exact 4D broadcast backward
  (permute+reshape), CE_BWD ctor/exec guards, conv_bwd_w/LN/RMSN guards;
  VM ndim!=2/tape/out_reg/shape; scheduler NULL-deref/errors; pool
  malloc+free/errors; arena checked grow; static 32B align + posix_memalign;
  v2 mkstemp/ftello/CONST/ROPE/scale; v1 tmp+FP32; quantizer/optimizer/vision;
  capped fetches; distill checks; tar-slip; .d purge. See CHANGELOG §V6
  and `docs/DESPOT_TRUTH_V2.md` §12 + `probe_v6`.

## Feature freeze

v11S/v11A3 historical freeze (not v12R1 scope):
- no new operators
- no new runtime subsystems
- no new training features
- no new model-format changes

v12R1 adds correctness within scope plus additive primitives only
(`broadcast_to_shape`, TANH/MSE, per-channel quant/dequant, pool timeout);
see `CHANGELOG.md` for deltas.

## V7 truth batch (this pass): the gate audited against itself

Four defects found and fixed, each by a method that does not trust the author:

- **`SUM_AXIS_ND` fell through to the vision router.** The branch computed
  correct values, had no terminating `return`, reached
  `if (n->op >= LANCIUS_OP_CONV2D)`, and `lancius_execute_vision_op` rejected
  opcode 42 with `UNSUPPORTED_OP`. Correct answer, then a false failure in the
  thread-local error that autodiff reads as "abort the whole graph".
- **45 autodiff abort paths leaked `tg->grad_nodes`** (72 bytes per failing
  call; ASan proved it; `audit_fault_injection` hit it on every run). Every
  abort now funnels through one `autodiff_abort()` helper.
- **`lancius_broadcast_to_shape` was stricter than the op it builds.** It
  demanded exact shape equality while its 4-D sibling and the executor accept
  NumPy trailing-rank with per-dim 1-or-equal. Consequence: the documented
  `SUM_AXIS_ND` VJP could never build, so R3-1's headline feature was not
  trainable end to end. Now exact against central differences at ~1e-9.
- **`test_path_bg` (960 B) and `audit_modern_llm` (640+ B) leaked their own
  buffers** by assigning `runtime_data` instead of binding ownership.

Four gates added, because the first three could be green while the library was
wrong:

| Gate | What it proves | Tally |
|---|---|---|
| `make check` | the whole gate: every audit, every example, every known-answer | see `docs/DESPOT_TRUTH_V2.md` §16 |
| `make check-oracle` | every kernel, graph op, and train-lib entry point recomputed in NumPy / PyTorch autograd / closed form / central differences | **306 comparisons, 0 skipped (torch present)**: 52/52 kernels + 45/45 graph ops + 185/185 train-lib + 11/11 conv2d-vs-torch + 13/13 reductions+softmax-vs-torch |
| `make check-2mc` | 2MC series gate: contract semantics (nonzero components, projective distinctness), wild prompt audit, expert seeds, GRPO gradient sign vs finite differences, conformal calibration, 2MC4 oracle/repair, C `feature_full.c` vs Python feature parity; plus 2MC5 shared exact language, 4 checkers, 821-task audit, strict G3/G4 splits, 722 expert programs, policy5 plumbing, N3 transformer, N4 library transfer and N5 round-trip checks; plus 2MC6 Python mirror of the seven exact primitives, 2256-task registry (4 new families), generator library/policies, projection idempotence (400/400 + matrix 256/256 + huge 64/64), orbit certificates/section, expanded residual-game rollouts (90 G3 / 120 G4), normal-form rank/unrank (300 grid pairs, 500/500), confusion/by-mask/by-regime coverage, 4 held-out root cases and 5-seed model results | **1476 checks, 0 failures on a clean tree** (`test_2mc_contract.py` 1201 + `test_2mc5_contract.py` 113 + `test_2mc6_contract.py` 162; the 2MC6 gate prints 172 in a working tree with the ignored seed-1..5 result files) |
| `make check-physics` | the physics/numerics substrate -- IEEE 754 constants, libm accuracy, the GELU/attention/RoPE constants, FMA contraction, kernel and scheduler determinism, the pool thread budget and the v2 model CRC -- against an independent reference that never executes Lancius | **56 checks, 0 failures** (ISO decimal arithmetic + zlib + the source papers; python3 stdlib only, no torch, no network) |
| `make check-sanitizers` | ASan + UBSan + LSan over the **instrumented library** and every audit (the old gate ran 3 binaries against an uninstrumented archive) | **43/43 clean** (the `SAN_AUDITS` list is the source of truth) |
| `make check-ubstrict` | UBSan alone, `-fno-sanitize-recover=all`, so signed overflow / shift / float-cast abort instead of warn | **33/33 clean** (the `ubstrict_sweep.sh` `AUDITS` list is the source of truth) |
| `make check-mutation` | real defects injected; the gate must go red | **19 caught, 1 verified-neutral, 0 holes, 0 skipped (20 tries)**, measured 2026-12-23 after repairing 4 stale mutation targets in `tools/audit/mutation_test.sh` (matmul index, forward RoPE base, global-clip threshold, L4-norm clip) |

Tallies in this table were re-measured on 2026-12-23. The standing oracle
count is **306** (52 kernels + 45 graph + 185 train-lib including the RL
losses and the log-softmax KL rows + 11 conv2d + 13 reductions/softmax);
V1.3-RC1 recorded 290 (52 + 45 + 169 + 11 + 13) and V1.2-Stable 284.

Seven gates run on every push (`check`, `check-long`, `check-sanitizers`,
`check-oracle`, `check-2mc`, `check-physics`, `check-ubstrict`); only
`check-mutation` is sampled to `main` + dispatch, because it rebuilds the
library once per mutation. Full record: `docs/DESPOT_TRUTH_V2.md` §16
(V9 §20, V10 §21).

**Tag note (`V1.3-RC2`).** An annotated tag `V1.3-RC2` exists on `ddfe5a8`
(2026-12-05, a 2M3 bridge commit whose version headers still say
v1.2.0/V1.2-Stable) and is an ancestor of `V1.3-RC1` (`efd87b9`,
2026-12-14). It predates RC1 and is not a released RC2; the tags were not
rewritten. Treat `V1.3-RC1` as the latest tagged release candidate and the
current working tree as post-RC1 unreleased.

Throughput is measured, not claimed, by `make bench_kernels`
(`examples/bench_kernels.c`): median of 7 timed calls after a warm-up, on
this machine, with the thread environment and the FLOP formula printed
beside every rate. It is deliberately not a gate member, because timing is
machine-dependent and must never be able to turn the suite red.

## V8 truth batch: every constant checked against its primary source

A finite difference proves the derivative of whatever function was implemented,
not that the intended function was implemented. If GELU's coefficient were
0.0447 rather than 0.044715, every finite difference and every known-answer test
would still pass. So §17 of `docs/DESPOT_TRUTH_V2.md` checks each constant,
equation and dataset fact against its published source.

**Verified exact:** GELU tanh form (Hendrycks & Gimpel 2016); LayerNorm biased
`1/n` variance and eps 1e-5 (Ba, Kiros & Hinton 2016); RMSNorm with no mean
subtraction (Zhang & Sennrich 2019); the `1/sqrt(d)` attention scale (Vaswani
2017); RoPE's `10000^(-2i/d)` schedule and its relative-position property (Su
et al. 2021); SiLU and SwiGLU (Hendrycks & Gimpel, Shazeer 2020); AdamW
decoupled decay and `sqrt(v_hat)+eps` placement (Loshchilov & Hutter 2019,
matching `torch.optim.AdamW` to 5.6e-16 over 20 steps); the SGDR cosine
schedule; gradient-norm clipping (Pascanu et al. 2013); GQA head grouping
(Ainslie et al. 2023); He init `sqrt(2/fan_in)` with conv `fan_in =
C_in*K_h*K_w` (He et al. 2015); the INT32 accumulator threshold, verified
arithmetically as `2147483647/(128*127) = 132104` exactly as the comment claims;
CRC-32 byte-identical to `zlib.crc32`; the online-softmax rescaling exact to
2.2e-16 against direct softmax; and the MNIST and CIFAR-10 container formats by
content invariants (IDX magic numbers, record counts, and the published class
balances — CIFAR-10's test split is exactly 1000 per class).

**One real error found and fixed:** the GELU comment claimed max deviation from
erf-exact GELU of `~2e-3`. Measured over a dense scan the true maximum is
**4.74e-04** at x = 2.699 (rms 1.42e-04) — the claim overstated the error 4x,
and the external oracle had inherited the same unverified number as its
acceptance bound. The comment is corrected and the oracle now **measures and
pins** both figures, so the next drift is caught rather than passed along.

**One divergence recorded, not changed:** the INT8 quantizer clamps to
`[-128,127]` where the TFLite spec and TensorRT both specify `[-127,127]`. It is
numerically inert, because `scale = max_abs/127` makes -128 unreachable, and
§17.2 explains why it is recorded rather than silently altered.

**Still unchecked, and said so:** the GELU `±10` clamps are a local guard rather
than part of the paper (verified exact in the limit); CIFAR-10 is normalised to
`[-1,1]` rather than PyTorch's per-channel statistics, a deliberate choice that
makes local numbers non-comparable to torchvision baselines without adjustment;
and `.tar.gz` digests cannot be compared across mirrors because gzip is not
byte-reproducible, so datasets are verified by content rather than digest.

## Validation batch — V1.2-Stable

Build clean under the extended strict flag set with `-Werror` on GCC 13.3.0,
GCC 14.4.0 and GCC 15.3.0 (67/67 translation units at both `-O1` and
`-O3 -mavx2 -mfma`); Clang 18.1.3 compile-clean on its compatible flag subset;
aarch64 cross build (GCC 14.2.0) produces 43 ARM64 binaries and 7 smoke
binaries pass under qemu-user; x86 ILP32 (`-m32`, GCC 14.4.0) is 67/67
compile-clean. All gates below are green on GCC 13, 14 and 15.

`audit_v7_hardening` 346/346
(H1-H9: sticky-error contract, softmax/attention stability at |z|=1e5, arena
32B alignment sweeping 4KB..1MB across the mmap/heap boundary, alignment cap,
quantizer exactness and error bound, fusion shape guard, full op table,
`broadcast_to_shape` contract at every rank, INT8 64-bit accumulation proven
at 204800 taps); `audit_regression_13c` 49/49,
`audit_known_answer` 165/165, `audit_transformer_known_answer` 265/265,
`audit_fp32_path` 19/19, `audit_fault_injection` 12/12,
`audit_sum_axis_nd` 21/21, `audit_train_bwd` 32/32,
`audit_train_converge` 12/12 green;
`make check`, `make check-long`, and `make check-sanitizers` green with
failure-propagating exit codes; `make check-ubstrict` 29 clean / 0 findings;
`make check-physics` 56 checks / 0 failures; `make check-mutation` 17 caught /
1 neutral / 0 holes / 2 skipped; external oracle 46/46 kernels, 45/45 graph,
169/169 train-lib, 11/11 conv2d, 13/13 reductions+softmax. broadcast/planner/
softmax/CE fixes verified
by the despot probe (`audit_despot_probe`, in the `make check` gate);
V2 fixes verified by `probe_v2` (SUM-3D, RESHAPE, SUM_AXIS, N-D fail-loud,
attention NaN→NUMERICAL) + `test_grad_check` (`8.6e-10`, `5.8e-8`);
V3 fixes verified by the same gate (no new gates needed: every finding was
a hardening of an already-gated path) plus pytorch parity
(`3.42e-07`, FP64 limits);
V4 fixes verified by the same gate plus new audits for race conditions,
quantization (per-channel + dequant), serialization portability, and CLI
security (fork+execvp).
R3 training-wrap verified by the same gates plus the new training gates (N-dim reduction exactness, norm/batched finite-diffs ~1e-9..1e-11, XOR convergence + determinism + checkpoint resume, global-norm clip).
V6 fixes verified by the same gates (all green from clean tree) plus
`probe_v6` (4D dim0/1/2/3 + multi-dim, CE_BWD, VM rank) and
`test_grad_check` still `8.6e-10`, `5.8e-8`.
V9 fixes verified by the same gates (all green from clean tree) plus
`temp/despot-v9/` reproducers (CE-NaN NUMERICAL, pool NULL_PTR, VM LIMIT +
trailing-HALT exactness) and oracle 276/276 0 skipped (torch present; the
V9-era count — the standing tally is 306/306 as of 2026-12-23; 290/290 at
V1.3-RC1).

### Cross-compiler / cross-architecture matrix

| Compiler / target | Version | Result |
|---|---|---|
| GCC x86-64 (host) | 13.3.0 | Stacked strict flags 67/67; full gate suite green |
| GCC x86-64 (container) | 14.4.0 | Stacked strict flags 67/67; full gate suite green; CMake static+shared |
| GCC x86-64 (container) | 15.3.0 | Stacked strict flags 67/67; full gate suite green; CMake static+shared |
| Clang x86-64 | 18.1.3 | 67/67 compile-clean (compatible flag subset; runtime not linked) |
| GCC aarch64 cross | 14.2.0 | 67/67 compile-clean; 43 binaries cross-built; 7 smoke binaries pass under qemu-user |
| GCC x86 ILP32 (`-m32`) | 14.4.0 | 67/67 compile-clean |

Portability fixes in this release are behaviour-neutral on 64-bit:
`(uintptr_t)` offset casts, `_POSIX_C_SOURCE 200809L` where `clock_gettime` is
used, an ILP32-safe autodiff capacity guard, `PRIu64` handle printing, removed
dead locals, pinned `v2_header` layout with `_Static_assert`, and a makefile
that derives `-mavx2 -mfma` from `$(CC) -dumpmachine` rather than the host.

## Despot V9 (2026-10-09): the gate audited against physics truth

Three parallel adversarial sweeps (math / programming / operational) + NumPy 2.5.1
+ torch 2.13 CPU + closed-form re-execution. 13 defects fixed: CE corrupt-label
NUMERICAL, INT8-matmul scale NUMERICAL, v2-only saves, v1 trunc-leak + LIMIT,
handle cookies + owner, pool_submit NULL_PTR, VM checked + HALT, planner
fail-closed, Python TOCTOU + inflate caps, CLI topk 1..100. Full record
`docs/DESPOT_TRUTH_V2.md` §20 + `CHANGELOG.md` V9.

## Operator status

`./lancius` (`examples/lancius_cli.c`) is the ordinary-user operator:
`quickstart`/`doctor`/`status`/`models [--check]`/`demo`/`help`, per-verb `--help`,
`datasets`/`train`/`run`/`info`/`convert`/`export`/`eval`/`generate`
(single-sequence decode over a saved 1-token graph; fails loud if the model is
not a decode graph), and a `tui`
that calls verbs directly (no re-exec), validates inputs, confirms long
trains, and pauses on ttys. User paths exec without a shell. `demo`
proves an install in one command; `make check` covers `info`/`run`/`eval`. `train_mnist/cifar10` stay manual-only
(see `KNOWN_LIMITATIONS.md`); `run_edge`/`parity_runner`/`run_trained_batch` are manual
parity runners, not gate members.

## Where to start reading

`docs/INDEX.md` is the consolidated documentation map. `docs/HOW_IT_WORKS.md`
is the canonical guide to how a model is defined, processed, executed, trained,
and proved correct. `docs/ARCHITECTURE.md` is the shape of the system; that
document is the mechanics. The current release notes are
`docs/releases/v13R1/GITHUB_RELEASE_V1.3-RC1.md`; the stable baseline's are
`docs/releases/v12R2/GITHUB_RELEASE_V1.2-Stable.md`.
