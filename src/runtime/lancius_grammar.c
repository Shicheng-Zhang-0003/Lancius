#include "lancius/lancius_grammar.h"
#include "lancius/lancius_error.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Dense tables larger than this are rejected (64M entries = 256 MB). */
#define DFA_MAX_ENTRIES ((size_t)64 * 1024 * 1024)

struct lancius_token_dfa {
    size_t n_states;
    size_t vocab;
    uint32_t start;
    uint32_t* table;   /* [n_states * vocab], UINT32_MAX = no transition */
    uint8_t* accept;   /* [n_states] */
};

lancius_token_dfa* lancius_token_dfa_create(size_t n_states, size_t vocab,
                                           uint32_t start_state,
                                           const uint32_t* accept_states,
                                           size_t n_accept) {
    if (n_states == 0 || vocab == 0 || start_state >= n_states) {
        lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE);
        return NULL;
    }
    if (n_states > DFA_MAX_ENTRIES / vocab) { lancius_set_error(LANCIUS_ERROR_LIMIT); return NULL; }
    if (!accept_states && n_accept > 0) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return NULL; }

    lancius_token_dfa* dfa = (lancius_token_dfa*)calloc(1, sizeof(*dfa));
    if (!dfa) { lancius_set_error(LANCIUS_ERROR_OOM); return NULL; }
    dfa->n_states = n_states;
    dfa->vocab = vocab;
    dfa->start = start_state;
    dfa->table = (uint32_t*)malloc(n_states * vocab * sizeof(uint32_t));
    dfa->accept = (uint8_t*)calloc(n_states, 1);
    if (!dfa->table || !dfa->accept) {
        lancius_token_dfa_destroy(dfa);
        lancius_set_error(LANCIUS_ERROR_OOM);
        return NULL;
    }
    for (size_t i = 0; i < n_states * vocab; i++) dfa->table[i] = UINT32_MAX;
    for (size_t i = 0; i < n_accept; i++) {
        if (accept_states[i] >= n_states) {
            lancius_token_dfa_destroy(dfa);
            lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE);
            return NULL;
        }
        dfa->accept[accept_states[i]] = 1;
    }
    return dfa;
}

void lancius_token_dfa_destroy(lancius_token_dfa* dfa) {
    if (!dfa) return;
    free(dfa->table);
    free(dfa->accept);
    free(dfa);
}

size_t lancius_token_dfa_n_states(const lancius_token_dfa* dfa) { return dfa ? dfa->n_states : 0; }
size_t lancius_token_dfa_vocab(const lancius_token_dfa* dfa) { return dfa ? dfa->vocab : 0; }

int lancius_token_dfa_set_transition(lancius_token_dfa* dfa, uint32_t from,
                                     uint32_t token, uint32_t to) {
    if (!dfa) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if ((size_t)from >= dfa->n_states || (size_t)token >= dfa->vocab || (size_t)to >= dfa->n_states) {
        lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE);
        return -1;
    }
    dfa->table[(size_t)from * dfa->vocab + token] = to;
    return 0;
}

int lancius_token_dfa_set_range(lancius_token_dfa* dfa, uint32_t from,
                                uint32_t begin, uint32_t end, uint32_t to) {
    if (!dfa) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if ((size_t)from >= dfa->n_states || (size_t)to >= dfa->n_states || begin > end || (size_t)end > dfa->vocab) {
        lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE);
        return -1;
    }
    for (uint32_t t = begin; t < end; t++) dfa->table[(size_t)from * dfa->vocab + t] = to;
    return 0;
}

int lancius_token_dfa_state(const lancius_token_dfa* dfa, const uint32_t* tokens,
                            size_t n, uint32_t* out_state) {
    if (!dfa || (!tokens && n > 0) || !out_state) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    uint32_t st = dfa->start;
    for (size_t i = 0; i < n; i++) {
        if ((size_t)tokens[i] >= dfa->vocab) { lancius_set_error(LANCIUS_ERROR_NUMERICAL); return -1; }
        uint32_t nx = dfa->table[(size_t)st * dfa->vocab + tokens[i]];
        if (nx == UINT32_MAX) { lancius_set_error(LANCIUS_ERROR_INVALID_MODEL); return -1; }
        st = nx;
    }
    *out_state = st;
    return 0;
}

int lancius_token_dfa_is_accept(const lancius_token_dfa* dfa, uint32_t state) {
    if (!dfa || (size_t)state >= dfa->n_states) return 0;
    return dfa->accept[state] ? 1 : 0;
}

size_t lancius_token_dfa_allowed(const lancius_token_dfa* dfa, uint32_t state) {
    if (!dfa || (size_t)state >= dfa->n_states) return 0;
    size_t count = 0;
    const uint32_t* row = dfa->table + (size_t)state * dfa->vocab;
    for (size_t v = 0; v < dfa->vocab; v++) if (row[v] != UINT32_MAX) count++;
    return count;
}

int lancius_token_dfa_filter(void* ctx, const uint32_t* tokens, size_t n_tokens,
                             double* logits, size_t vocab) {
    lancius_token_dfa* dfa = (lancius_token_dfa*)ctx;
    if (!dfa || !logits) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (vocab != dfa->vocab) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return -1; }
    uint32_t st = 0;
    if (lancius_token_dfa_state(dfa, tokens, n_tokens, &st) != 0) return -1;
    const uint32_t* row = dfa->table + (size_t)st * dfa->vocab;
    size_t allowed = 0;
    for (size_t v = 0; v < vocab; v++) {
        if (row[v] == UINT32_MAX) {
            logits[v] = -INFINITY;
        } else {
            allowed++;
        }
    }
    if (allowed == 0) {
        /* Dead end: no token can continue, so generation must stop loudly
         * rather than sample from an all-masked row. */
        lancius_set_error(LANCIUS_ERROR_INVALID_MODEL);
        return -1;
    }
    return 0;
}
