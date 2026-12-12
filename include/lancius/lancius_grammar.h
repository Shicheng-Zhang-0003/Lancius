/**
 * @file lancius_grammar.h
 * @brief Token-level DFA for grammar-constrained decoding.
 *
 * A creation model should be unable to emit an invalid step. This is the
 * engine behind the lancius_logits_filter_fn hook: the user (or an offline
 * compiler) supplies a DFA over token ids, and the filter masks every token
 * that has no transition from the current state with -INFINITY before
 * sampling.
 *
 * The transition table is dense [n_states, vocab] of uint32 state ids with
 * UINT32_MAX as "no transition"; size is bounded and rejected loudly when
 * too large. The state is recomputed from the token history on every call
 * (O(history)), so the filter is stateless and safe to call from the
 * generation loop.
 */
#ifndef LANCIUS_GRAMMAR_H
#define LANCIUS_GRAMMAR_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct lancius_token_dfa lancius_token_dfa;

/*
 * n_states > 0, vocab > 0, start_state < n_states, every accept state
 * < n_states. accept_states may be NULL when n_accept is 0.
 */
lancius_token_dfa* lancius_token_dfa_create(size_t n_states, size_t vocab,
                                           uint32_t start_state,
                                           const uint32_t* accept_states,
                                           size_t n_accept);
void lancius_token_dfa_destroy(lancius_token_dfa* dfa);

size_t lancius_token_dfa_n_states(const lancius_token_dfa* dfa);
size_t lancius_token_dfa_vocab(const lancius_token_dfa* dfa);

int lancius_token_dfa_set_transition(lancius_token_dfa* dfa, uint32_t from,
                                     uint32_t token, uint32_t to);
/* All tokens in [begin, end) from `from` go to `to` (ranges may be chained;
 * later writes win). */
int lancius_token_dfa_set_range(lancius_token_dfa* dfa, uint32_t from,
                                uint32_t begin, uint32_t end, uint32_t to);

/* State after `n` tokens: 0 on success, -1 with a thread-local error when
 * the sequence has no transition. */
int lancius_token_dfa_state(const lancius_token_dfa* dfa, const uint32_t* tokens,
                            size_t n, uint32_t* out_state);
int lancius_token_dfa_is_accept(const lancius_token_dfa* dfa, uint32_t state);

/* Number of allowed tokens from `state`. */
size_t lancius_token_dfa_allowed(const lancius_token_dfa* dfa, uint32_t state);

/*
 * lancius_logits_filter_fn adapter: masks disallowed tokens with
 * -INFINITY. Returns nonzero (with a thread-local error) when the history
 * already left the DFA or the current state is a dead end.
 */
int lancius_token_dfa_filter(void* ctx, const uint32_t* tokens, size_t n_tokens,
                             double* logits, size_t vocab);

#ifdef __cplusplus
}
#endif

#endif /* LANCIUS_GRAMMAR_H */
