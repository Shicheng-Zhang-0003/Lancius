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

#include "lancius/lancius_tokenizer.h"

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

/*
 * Character-level DFA: the source language a token DFA is compiled from.
 * Transitions are over bytes (256 per state), UINT32_MAX = no transition.
 */
typedef struct lancius_char_dfa lancius_char_dfa;

lancius_char_dfa* lancius_char_dfa_create(size_t n_states, uint32_t start_state);
void lancius_char_dfa_destroy(lancius_char_dfa* dfa);
size_t lancius_char_dfa_states(const lancius_char_dfa* dfa);
uint32_t lancius_char_dfa_start(const lancius_char_dfa* dfa);
int lancius_char_dfa_set_transition(lancius_char_dfa* dfa, uint32_t from, uint8_t byte, uint32_t to);
/* All bytes in [begin, end) from `from` go to `to`. */
int lancius_char_dfa_set_range(lancius_char_dfa* dfa, uint32_t from, uint8_t begin, uint8_t end, uint32_t to);
int lancius_char_dfa_set_accept(lancius_char_dfa* dfa, uint32_t state, int accept);
int lancius_char_dfa_accepts(const lancius_char_dfa* dfa, uint32_t state);

/* Walk `text` through the DFA (no acceptance requirement). Returns 0 and the
 * final state, or -1 with a thread-local error when the text leaves it. */
int lancius_char_dfa_match(const lancius_char_dfa* dfa, const char* text, size_t n,
                           uint32_t* out_state);

/*
 * JSON value grammar (RFC 8259) as a character DFA with nesting bounded by
 * max_depth (1..8). Strings support the standard escapes including \uXXXX,
 * numbers the full JSON form, and insignificant whitespace is allowed where
 * JSON allows it. This is the front-end the token-DFA compiler consumes:
 *   lancius_token_dfa_compile(lancius_json_char_dfa(4), tokenizer, cap)
 */
lancius_char_dfa* lancius_json_char_dfa(size_t max_depth);

/*
 * Compile a character DFA against a tokenizer's vocabulary into a token DFA.
 *
 * A token-DFA state is the set of possible character states after its token
 * sequence (token boundaries make the match nondeterministic). A token is
 * allowed from a state when at least one member can consume all of its
 * bytes; the state is accepting when any member is accepting.
 *
 * Returns NULL with a thread-local error when the state count would exceed
 * max_states (the language is too large for the dense table), or when the
 * tokenizer has a token longer than 1024 bytes.
 */
lancius_token_dfa* lancius_token_dfa_compile(const lancius_char_dfa* cd,
                                             const lancius_tokenizer* tk,
                                             size_t max_states);

#ifdef __cplusplus
}
#endif

#endif /* LANCIUS_GRAMMAR_H */
