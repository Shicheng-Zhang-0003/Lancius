/**
 * @file lancius_decode.h
 * @brief Single-sequence decode session for a 1-token generation graph.
 *
 * A training graph and an inference graph have different shapes. This
 * session operates on a graph whose sequence axis is 1: one token id and
 * (optionally) one absolute position go in, `[1, vocab]` logits come out,
 * and every ATTENTION/GQA node owns a KV cache across calls.
 *
 * The graph is inspected rather than annotated, so an exported `.lancius`
 * file needs no format change:
 *   - the output is the unique unconsumed rank-2 node with shape [1,V], V>1
 *   - the token input is the id operand of the EMBEDDING whose weight has
 *     V rows
 *   - the position input is the id operand of the other EMBEDDING (its
 *     weight rows are the default max sequence length)
 *   - each ATTENTION/GQA node gets one cache sized from its [1,H,D] shape
 *     (GQA caches the KV heads); RoPE nodes feeding a layer share its cache
 *     so decode rotations use the absolute position, not 0
 *
 * The session borrows the graph; the caller keeps it alive. It is not
 * thread-safe (the KV caches are mutable); use one session per thread.
 */
#ifndef LANCIUS_DECODE_H
#define LANCIUS_DECODE_H

#include <stddef.h>
#include <stdint.h>

#include "lancius/lancius_ir.h"
#include "lancius/lancius_sampling.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lancius_decode_session lancius_decode_session;

/*
 * Build a session by inspecting `g`. `max_seq` bounds every layer's cache;
 * pass 0 to use the position-embedding row count. Returns NULL with a
 * thread-local error when the graph does not match the contract (ambiguous
 * output, missing token embedding, no position input and max_seq == 0,
 * non-unit attention sequence, allocation failure).
 */
lancius_decode_session* lancius_decode_session_create(lancius_graph* g, size_t max_seq);
void lancius_decode_session_destroy(lancius_decode_session* s);

/* Batched variant: the graph's token input, every ATTENTION/GQA node and the
 * [batch,V] output must all have batch as their leading dimension. Caches get
 * one slot per sequence with independent lengths. */
lancius_decode_session* lancius_decode_session_create_batched(lancius_graph* g, size_t max_seq, size_t batch);
size_t lancius_decode_session_batch(const lancius_decode_session* s);

/* Paged variant: each layer's cache allocates block_size-token blocks on
 * demand, so memory tracks live tokens instead of batch * max_seq.
 * block_size 0 is the contiguous cache (same as create_batched). */
lancius_decode_session* lancius_decode_session_create_batched_paged(lancius_graph* g, size_t max_seq,
                                                                    size_t batch, size_t block_size);

size_t lancius_decode_session_vocab(const lancius_decode_session* s);
size_t lancius_decode_session_max_seq(const lancius_decode_session* s);
size_t lancius_decode_session_layer_count(const lancius_decode_session* s);

/* Forget all cached K/V. The next step starts at position 0. */
int lancius_decode_session_reset(lancius_decode_session* s);

/* Forget one sequence's cached K/V (a batched session); other slots are
 * untouched. Returns -1 for an out-of-range slot. */
int lancius_decode_session_reset_at(lancius_decode_session* s, size_t index);

/* Copy slot src's cached K/V into slot dst (beam branching). */
int lancius_decode_session_copy_slot(lancius_decode_session* s, size_t dst, size_t src);

/*
 * Feed one token at absolute position `pos` and write `vocab` logits.
 * `pos` must be < max_seq. Returns 0 on success, -1 with a thread-local
 * error otherwise.
 */
int lancius_decode_session_step(lancius_decode_session* s, uint32_t token,
                                size_t pos, double* logits_out);

/* Batched step: one token and one absolute position per sequence; logits_out
 * receives batch * vocab doubles ([batch, vocab]). `positions` may be NULL
 * only when the graph has no position input (RoPE/cache-position models). */
int lancius_decode_session_step_batched(lancius_decode_session* s,
                                        const uint32_t* tokens,
                                        const size_t* positions,
                                        double* logits_out);

/*
 * `lancius_logits_fn` adapter (see lancius_sampling.h). It re-feeds the
 * full sequence when the caller rewinds, otherwise only the new suffix.
 * Requires at least one token: a causal decode graph has no logits for an
 * empty prompt, so seed a BOS token when the prompt is empty.
 * Usage:
 *   lancius_generate(&sampler, lancius_decode_logits_fn, session, vocab, ...)
 */
int lancius_decode_logits_fn(void* ctx, const uint32_t* tokens, size_t n_tokens,
                             double* logits_out);

/*
 * Score a complete sequence under the model: sum of log-probabilities of
 * each token given its prefix (the first token is conditioned on nothing).
 * The session is reset first and left at the end of the sequence. Useful as
 * a `lancius_score_fn` for lancius_generate_best_of (likelihood reranking).
 * Returns 0, or -1 with a thread-local error (empty/too-long sequence, bad id).
 */
int lancius_decode_score_sequence(lancius_decode_session* s,
                                  const uint32_t* tokens, size_t n_tokens,
                                  double* logprob_out);

/*
 * Adapter for lancius_generate_batched (see lancius_sampling.h): drives a
 * batched session from a [batch, stride] token matrix. Initialize as
 * {session, 0}. All rows share the same token index as position, which is
 * what the batched generation loop guarantees for active rows.
 */
typedef struct {
    lancius_decode_session* session;
    size_t fed;
} lancius_decode_batch_adapter;

int lancius_decode_batched_logits_fn(void* ctx, const uint32_t* tokens,
                                     size_t stride, size_t n_tokens,
                                     size_t batch, double* logits_out);

/*
 * Beam search over a batched decode session. The session must have exactly
 * 2 * beam_width slots (the two halves are the current and next beam sets,
 * so branching a beam is a slot copy). EOS-terminated hypotheses are kept
 * aside; the best raw cumulative log-probability wins at the end (no length
 * normalization). Returns the prompt + generated sequence in out_tokens.
 */
typedef struct {
    size_t beam_width;     /* >= 1; session batch must be 2 * this */
    size_t max_new;
    double temperature;    /* <= 0 means 1 (raw log-probs) */
    uint32_t eos_token;
    int has_eos;
} lancius_beam_config_t;

int lancius_generate_beam(lancius_decode_session* s,
                          const uint32_t* prompt, size_t prompt_len,
                          const lancius_beam_config_t* cfg,
                          uint32_t* out_tokens, size_t out_cap, size_t* out_len,
                          double* best_logprob);

/* Verifier-guided variant: every final hypothesis is scored by `value`
 * (higher is better, e.g. a judge or value head) and the best one wins,
 * instead of the raw LM score. best_logprob still reports the winner's LM
 * score; best_value gets its value. */
int lancius_generate_beam_ranked(lancius_decode_session* s,
                                 const uint32_t* prompt, size_t prompt_len,
                                 const lancius_beam_config_t* cfg,
                                 lancius_score_fn value, void* value_ctx,
                                 uint32_t* out_tokens, size_t out_cap, size_t* out_len,
                                 double* best_logprob, double* best_value);

/*
 * MCTS over token sequences with a value model (PUCT / UCT).
 *
 * Each simulation selects a path from the root by PUCT, expands one child at
 * the selected leaf (the highest-prior token not yet tried), evaluates it
 * with `value` (the judge/value head: higher is better) and backs the value
 * up. Paths are recomputed through the session each simulation (the tree
 * stores no KV caches), so the search is memory-light: O(max_nodes) tree
 * entries. After `simulations` the most-visited child chain is returned.
 */
typedef struct {
    size_t simulations;   /* >= 1 */
    size_t max_children;  /* per node, >= 1 */
    size_t max_nodes;     /* tree capacity, >= 1 + max_children */
    size_t max_new;       /* depth bound */
    double c_puct;        /* exploration constant, e.g. 1.5 */
    uint32_t eos_token;
    int has_eos;
} lancius_mcts_config_t;

int lancius_generate_mcts(lancius_decode_session* s,
                          const uint32_t* prompt, size_t prompt_len,
                          const lancius_mcts_config_t* cfg,
                          lancius_score_fn value, void* value_ctx,
                          uint32_t* out_tokens, size_t out_cap, size_t* out_len,
                          double* best_value);

#ifdef __cplusplus
}
#endif

#endif /* LANCIUS_DECODE_H */
