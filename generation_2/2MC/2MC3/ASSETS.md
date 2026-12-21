# 2MC3 asset inventory - what the repo already gives us

Status: **inventory (2026-12-21)**. Every item below exists in the tree and
is mapped to the 2MC3 research program (wild creation, exact verification,
abstraction learning). Nothing here is new code; this is the "everything
that can be of use" map.

## 1. Exact-math substrate

| asset | where | use for 2MC3 |
|---|---|---|
| Exact rationals + checked integer arithmetic | `src/core`, `docs/MATHEMATICS.md` §1 | witnesses and residuals are exact, never float-judged |
| 21 exact algorithm checkers | `tools/prm/algos.py`, `verifier5.py` | reward oracles for multi-grammar creation |
| Construction checkers (`poly_vector_create`, `poly_vector_zero`) | `generation_2/2M/2M1/feature_extractor.py` | first two 2MC3 grammars |
| Parameter parsers + acceptable-final sets | `feature_extractor.py` (`parse_params_from_problem`, `acceptable_final_values`) | wild prompt audit; fail-closed contract |
| Python/C parser parity | `feature_full.c`, `check_parser_parity.py` | keep the wild generator honest against the C path |
| Defect injection with realizability proofs | `verifier5.level_realized` | hard negatives that are provably wrong |

## 2. Learning machinery

| asset | where | use for 2MC3 |
|---|---|---|
| Graph autodiff (clone-transform VJP) | `src/math/lancius_autodiff.c` | any new loss/architecture without a new engine |
| MLP creation trainer (MSE/BCE, `--skip`, `--init-from`, resume) | `examples/train_create.c` | value/proposal heads now; v2 checkpoint with linear skip |
| Transformer stack, attention/GQA, KV cache, norms | `include/lancius/lancius_transformer.h`, `lancius_layers.h` | program-token policy over sequences |
| Loss library: MSE, BCE-with-logits, CE, margin ranking, DPO, PPO, GRPO, KL rows, GAE | `include/lancius/lancius_losses.h` | verifiable-reward RL without inventing the objective |
| Optimizers SGD/SGDM/AdamW, schedulers, EMA, clipping | `lancius_framework.h`, `lancius_train.h` | standard training dynamics; EMA for search checkpoints |
| Distributed ring all-reduce | `lancius_distributed.h` | optional parallel fold/library sweeps |
| Metrics + JSONL/TensorBoard | `lancius_metrics.h` | every experiment recorded |

## 3. Generation and search at inference

| asset | where | use for 2MC3 |
|---|---|---|
| Sampling (top-k/p, min-p, repetition penalty, history) | `lancius_sampling.h` | program-token sampling |
| Best-of-N with arbitrary score callback | `lancius_generate_best_of` | rank candidates by exact checker |
| Rejection sampling (STaR-style) | `lancius_rejection_sample` | self-training on accepted programs |
| Majority / self-consistency | `lancius_generate_majority` | answer voting for the root grammar |
| Batched generation | `lancius_generate_batched` | fold sweeps |
| Constrained generation by DFA | `lancius_generate_constrained`, `lancius_grammar.h` | **generate only syntactically valid programs** |
| Token/char DFA compilation (incl. JSON DFA) | `lancius_token_dfa_compile`, `lancius_json_char_dfa` | compile the program grammar into a token DFA |
| Decode session + streaming | `lancius_decode.h` | interactive wild-prompt loop |

## 4. Program and grammar tooling

| asset | where | use for 2MC3 |
|---|---|---|
| Program representations + anti-unification + MDL library learner | `generation_2/2MC/2MC3/scripts/program_library.py` | abstraction discovery (measured -51%/-61% held-out DL) |
| Bounded enumerators (coefficient and second grammar) | `bounded_enumerator.py`, `second_grammar_enumerator.py` | search floors any learned proposal must beat |
| Wild task generator + audits (545 tasks) | `wild_common.py` | split-by-template/parameter discipline |
| Value/world-model corpora and evaluators | `gen_value_corpus.py`, `eval_value_search.py`, `gen_world_corpus.py`, `eval_world_repair.py` | measured negatives to build past |
| Second grammar tasks | `wild_polyzero.py` | transfer tests |

## 5. Decision/evidence mathematics already implemented

`docs/MATHEMATICS.md` §7 and §9: Wald SPRT, log-opinion pooling, HARQ
evidence accumulation, value-of-information stopping, conformal thresholds,
cycle/stall certificates, persistence merge trees, sheaf coherence,
spectral embeddings. Directly reusable for search stopping, candidate
ranking and calibrated acceptance.

## 6. Data and measurement

- Sparse I7 corpus, 2MC1 content/predicate corpora, per-family slices,
  corpus v2 splits (fixed holdout + folds), pooled v2.
- Rational creation corpus (370/132/834) and the wild task corpora.
- Evaluators: `eval_creation_2mc1[_pred].py`, `eval_creation_2mc2_pred.py`,
  `calibrate_creation_2mc2_pred.py`, `stress_creation_2mc2_pred.py`,
  `eval_polyvec_rational.py`, `stress_polyvec_rational.py`.
- Frozen contracts: `2MC2/EVAL_CONTRACT.md`, `2MC3/README.md`.

## 7. Highest-leverage combinations

1. **Constrained program generation + exact checker + GRPO.**
   `lancius_token_dfa_compile` (program grammar) + `train_grpo`
   (verifiable reward) is the core 2MC3 loop, and nearly all of it exists.
2. **Best-of / rejection sampling with the checker as the score callback**
   for test-time search before any new architecture.
3. **Library learning as the abstraction mechanism**, feeding the grammar
   that the DFA constrains.
4. **Fisher/SPRT/conformal machinery** for when to stop searching.
5. **Equivariant or scale-aware features** as the representation fix the
   world-model result demands.

## 8. Gaps to build

- A token-level grammar/DFA for the program language (currently programs
  are Python terms, not a token stream).
- An exact-checker reward callback wired into `train_grpo` for creation
  (the verifier path exists; the creation path does not).
- An MCTS/best-first search harness over programs with the checker.
- A differentiable semantic loss op (t-norm compilation of the checker) -
  not in the op table today.
- E-graph-based library composition (current learner only specializes).
- Equivariant layers for rational scaling (not present).

## 9. Measured dead ends - do not re-litigate

- Bigger models: 29.66M did not beat 1.647M on v2 families.
- MSE as a ranking signal (`docs/MATHEMATICS.md` §10).
- Absolute content-permutation bacc <= 0.65 gate (unreachable on I7).
- Per-family specialization without pooling.
- A plain tanh MLP for exact arithmetic (world-model repair 0.000).
- Cross-grammar abstraction transfer without a shared representation.
